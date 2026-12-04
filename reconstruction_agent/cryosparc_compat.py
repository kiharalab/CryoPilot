"""Accept values from CryoSPARC that the installed cryosparc-tools does not know.

cryosparc-tools checks each answer from CryoSPARC against its own models. Many
fields are a fixed list of text values, and one value that is not in the list
fails the whole call. A CryoSPARC release can add a value before a
cryosparc-tools release has it: CryoSPARC 5.1 gives a project the import status
"accepted", which cryosparc-tools 5.0 does not have, so one such project made
every project list fail.

``accept_new_values`` puts a guard around the decoder of the API client. The
strict check always runs first. When an answer fails only because of unknown
text values, the guard adds each value to the list of its field, builds the
changed models again, and reads the answer again. All other errors stay as
they are: a missing field or a wrong type still fails the call.
"""

from __future__ import annotations

import threading
import types
import warnings
from typing import Annotated, Any, Literal, Union, get_args, get_origin

from pydantic import BaseModel, RootModel, ValidationError

# One answer can need more than one round when a parent model was built before its child changed.
MAX_ROUNDS = 4

_lock = threading.RLock()
_state = threading.local()
_reported: set[tuple[str, str, str]] = set()
_UNIONS = (Union, types.UnionType)
_COLLECTIONS = (list, set, frozenset, tuple)


class _Unclear(Exception):
    """The place of an error is inside a choice between models, so nothing is learned from it."""


def _is_model(annotation: Any) -> bool:
    return isinstance(annotation, type) and issubclass(annotation, BaseModel)


def _field_name(model: type[BaseModel], part: Any) -> str | None:
    """The field of ``model`` that an error location part names, by name or by alias."""

    if not isinstance(part, str):
        return None
    if part in model.model_fields:
        return part
    for name, field in model.model_fields.items():
        if part in (field.alias, field.validation_alias):
            return name
    return None


def _has_text_values(annotation: Any) -> bool:
    """True when ``annotation`` has a list of text values outside of any nested model."""

    if get_origin(annotation) is Literal:
        return any(isinstance(value, str) for value in get_args(annotation))
    if _is_model(annotation):
        return False
    return any(_has_text_values(arg) for arg in get_args(annotation))


def _owners(annotation: Any, loc: tuple[Any, ...]) -> set[tuple[type[BaseModel], str]]:
    """Each ``(model, field)`` that the error location ``loc`` can mean, from ``annotation`` down."""

    origin = get_origin(annotation)
    if origin is Annotated:
        return _owners(get_args(annotation)[0], loc)
    if origin in _UNIONS:
        choices = [arg for arg in get_args(annotation) if arg is not type(None)]
        if sum(1 for choice in choices if _is_model(choice)) > 1:
            # A value that fits none of several models can be the one that selects the model.
            raise _Unclear
        found: set[tuple[type[BaseModel], str]] = set()
        for choice in choices:
            found |= _owners(choice, loc)
        return found
    if origin in _COLLECTIONS:
        if not loc or not isinstance(loc[0], int):
            return set()
        found = set()
        for arg in get_args(annotation):
            if arg is not Ellipsis:
                found |= _owners(arg, loc[1:])
        return found
    if origin is dict:
        args = get_args(annotation)
        return _owners(args[1], loc[1:]) if loc and len(args) == 2 else set()
    if not _is_model(annotation) or not loc:
        return set()
    if issubclass(annotation, RootModel):
        return _owners(annotation.model_fields["root"].annotation, loc)
    name = _field_name(annotation, loc[0])
    if name is None:
        return set()
    field_type = annotation.model_fields[name].annotation
    deeper = _owners(field_type, loc[1:])
    if deeper:
        return deeper
    return {(annotation, name)} if _has_text_values(field_type) else set()


def _with_values(annotation: Any, values: set[str]) -> Any:
    """``annotation`` with ``values`` added to each list of text values outside of nested models."""

    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Literal:
        if not any(isinstance(value, str) for value in args):
            return annotation
        return Literal[(*args, *sorted(values - set(args)))]
    if origin is Annotated:
        return Annotated[(_with_values(args[0], values), *annotation.__metadata__)]
    if origin in _UNIONS:
        return Union[tuple(_with_values(arg, values) for arg in args)]
    if origin in _COLLECTIONS or origin is dict:
        return origin[tuple(arg if arg is Ellipsis else _with_values(arg, values) for arg in args)]
    return annotation


def _models_in(annotation: Any) -> set[type[BaseModel]]:
    if _is_model(annotation):
        return {annotation}
    found: set[type[BaseModel]] = set()
    for arg in get_args(annotation):
        found |= _models_in(arg)
    return found


def _rebuild(changed: set[type[BaseModel]], top: type[BaseModel]) -> None:
    """Build ``changed`` again, and then each model that holds one of them, the inner models first."""

    from cryosparc import registry

    models = {model for model in registry.REGISTERED_MODEL_CLASSES.values() if _is_model(model)} | changed | {top}
    children: dict[type[BaseModel], set[type[BaseModel]]] = {}
    pending = list(models)
    while pending:
        model = pending.pop()
        if model in children:
            continue
        children[model] = set()
        for field in model.model_fields.values():
            children[model] |= _models_in(field.annotation)
        pending.extend(children[model])

    affected = set(changed)
    grew = True
    while grew:
        grew = False
        for model, inner in children.items():
            if model not in affected and inner & affected:
                affected.add(model)
                grew = True

    done: set[type[BaseModel]] = set()

    def build(model: type[BaseModel]) -> None:
        if model in done or model not in affected:
            return
        done.add(model)
        for inner in children[model]:
            build(inner)
        model.model_rebuild(force=True)

    for model in affected:
        build(model)


def _learn(model: type[BaseModel], error: ValidationError) -> bool:
    """Add the unknown text values of ``error`` to their fields. False when the error is of another kind."""

    wanted: dict[tuple[type[BaseModel], str], set[str]] = {}
    for item in error.errors(include_url=False):
        value = item.get("input")
        if item.get("type") != "literal_error" or not isinstance(value, str):
            return False
        try:
            owners = _owners(model, tuple(item["loc"]))
        except _Unclear:
            return False
        if len(owners) != 1:
            return False
        wanted.setdefault(next(iter(owners)), set()).add(value)

    with _lock:
        changed: set[type[BaseModel]] = set()
        for (owner, name), values in wanted.items():
            field = owner.model_fields[name]
            widened = _with_values(field.annotation, values)
            if widened != field.annotation:
                field.annotation = widened
                changed.add(owner)
        # Also when nothing changed here: another answer can have changed the field
        # while a model that holds it still has the old check.
        _rebuild(changed or {owner for owner, _ in wanted}, model)
        new = sorted({(owner.__name__, name, value) for (owner, name), values in wanted.items() for value in values} - _reported)
        _reported.update(new)
    for owner_name, name, value in new:
        warnings.warn(
            f"CryoSPARC sent the value {value!r} for {owner_name}.{name}. "
            "The installed cryosparc-tools does not know this value, and it is accepted as it is.",
            stacklevel=2,
        )
    return True


def accept_new_values() -> None:
    """Put the guard around the decoder of the cryosparc-tools API client. Safe to call many times."""

    from cryosparc import api, registry

    with _lock:
        strict = getattr(api, "_decode_json_response", None)
        if strict is None:
            warnings.warn("This cryosparc-tools has another decoder, so new CryoSPARC values are not accepted.", stacklevel=2)
            return
        if getattr(strict, "accepts_new_values", False):
            return

        def one_model_choice(value: Any, schema: dict) -> dict | None:
            """The only choice of an ``anyOf`` that ``value`` can be, when that choice is a model."""

            fits = getattr(api, "_matches_schema_type", None)
            if fits is None:
                return None
            choices = [choice for choice in schema["anyOf"] if fits(value, choice)]
            if len(choices) == 1 and "$ref" in choices[0]:
                return choices[0]
            return None

        def decode(value: Any, schema: dict):
            if value is None or not schema:
                return strict(value, schema)
            if "anyOf" in schema:
                choice = one_model_choice(value, schema)
                if choice is not None:
                    try:
                        return decode(value, choice)
                    except (TypeError, ValueError):
                        pass
                # The decoder tries each choice and a failure selects the next one, so nothing is learned here.
                _state.choosing = getattr(_state, "choosing", 0) + 1
                try:
                    return strict(value, schema)
                finally:
                    _state.choosing -= 1
            model = registry.model_for_ref(schema["$ref"]) if "$ref" in schema else None
            if not _is_model(model) or getattr(_state, "choosing", 0):
                return strict(value, schema)
            for _ in range(MAX_ROUNDS):
                try:
                    return strict(value, schema)
                except ValidationError as error:
                    try:
                        learned = _learn(model, error)
                    except Exception:
                        # The models keep their strict checks, and the caller gets the error of CryoSPARC's answer.
                        learned = False
                    if not learned:
                        raise error
            return strict(value, schema)

        decode.accepts_new_values = True  # type: ignore[attr-defined]
        api._decode_json_response = decode
