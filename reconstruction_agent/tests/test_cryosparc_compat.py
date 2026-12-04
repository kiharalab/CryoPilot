"""A text value that the installed cryosparc-tools does not know must not fail a whole answer.

The tests go through the decoder of the real cryosparc-tools API client, because
the fake clients of the other tests do not validate anything. Each unknown value
is one that no cryosparc-tools version has, so the tests do the same work with
cryosparc-tools 5.0 and 5.1. All answers here are made up.
"""

import time
import warnings
from typing import Dict, List, Literal, Optional, Union

import pytest
from pydantic import BaseModel, RootModel, ValidationError

import cryosparc.tools  # noqa: F401 - registers the models, as the program does
from cryosparc import api, registry
from cryosparc.models.job_register import JobRegister
from cryosparc.models.job_spec import InputSpec
from cryosparc.models.project import Project

from cryosparc_compat import accept_new_values

accept_new_values()


def ref(name):
    return {"$ref": f"#/components/schemas/{name}"}


def project(number, import_status, **changes):
    answer = {
        "uid": f"P{number}",
        "uid_num": number,
        "project_dir": f"/data/P{number}",
        "owner_user_id": "user-1",
        "title": f"Project {number}",
        "size_last_updated": "2026-12-01T00:00:00Z",
        "import_status": import_status,
    }
    answer.update(changes)
    return answer


def decode_projects(*answers):
    return api._decode_json_response(list(answers), {"type": "array", "items": ref("Project")})


# ------------------------------------------------------------------ the reported case
def test_a_project_with_a_new_import_status_is_read():
    answers = [project(1, "complete"), project(2, "status-of-a-later-release"), project(3, None)]
    with pytest.raises(ValidationError, match="import_status"):
        Project.model_validate(answers[1])

    with pytest.warns(UserWarning, match="status-of-a-later-release.*Project.import_status"):
        projects = decode_projects(*answers)

    assert [item.import_status for item in projects] == ["complete", "status-of-a-later-release", None]
    assert [item.uid for item in projects] == ["P1", "P2", "P3"]


def test_a_value_is_reported_one_time_only():
    decode_projects(project(1, "status-reported-once"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert decode_projects(project(2, "status-reported-once"))[0].import_status == "status-reported-once"


@pytest.mark.parametrize(
    "changes, message",
    [
        ({"uid_num": "not a number"}, "uid_num"),
        ({"title": None}, "title"),
    ],
)
def test_other_errors_still_fail_and_teach_nothing(changes, message):
    answer = project(4, "status-beside-another-error", **changes)
    with pytest.raises(ValidationError, match=message):
        decode_projects(answer)
    with pytest.raises(ValidationError, match="import_status"):
        Project.model_validate(project(5, "status-beside-another-error"))


def test_a_status_that_is_not_text_still_fails():
    with pytest.raises(ValidationError, match="import_status"):
        decode_projects(project(8, 7))


def test_a_missing_field_still_fails():
    answer = project(6, "complete")
    del answer["project_dir"]
    with pytest.raises(ValidationError, match="project_dir"):
        decode_projects(answer)


def test_an_answer_that_can_be_empty_is_read_as_a_model():
    schema = {"anyOf": [ref("Project"), {"type": "null"}]}
    found = api._decode_json_response(project(7, "status-of-an-optional-answer"), schema)
    assert isinstance(found, Project) and found.import_status == "status-of-an-optional-answer"
    assert api._decode_json_response(None, schema) is None


def test_the_guard_is_applied_once_and_by_the_agent_wrapper():
    decoder = api._decode_json_response
    accept_new_values()
    import cryosparc_repl  # noqa: F401

    assert api._decode_json_response is decoder


# ------------------------------------------------------------------ nested models of the real client
def test_new_values_deep_in_the_job_register_are_read():
    """The job register holds one input model for each input of each job type, inside two other models."""

    def inputs(count, kind):
        return {
            f"input_{index}": {"type": kind, "title": f"Input {index}", "match_result_by": "name_then_a_later_rule"}
            for index in range(count)
        }

    def spec(name, stability, kind):
        return {
            "type": name,
            "title": name,
            "shorttitle": name,
            "description": "A made-up job type.",
            "stability": stability,
            "category": "utilities",
            "inputs": inputs(125, kind),
            "outputs": {},
            "params": {},
        }

    answer = {
        "categories": {"utilities": "Utilities"},
        "specs": [spec("first_job", "stable", "particle"), spec("second_job", "stability-of-a-later-release", "input-kind-of-a-later-release")],
    }
    started = time.monotonic()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        register = api._decode_json_response(answer, ref("JobRegister"))
    seconds = time.monotonic() - started

    assert isinstance(register, JobRegister)
    first, second = register.specs
    assert first.stability == "stable" and second.stability == "stability-of-a-later-release"
    assert {item.type for item in first.inputs.root.values()} == {"particle"}
    assert {item.type for item in second.inputs.root.values()} == {"input-kind-of-a-later-release"}
    assert len(second.inputs.root) == 125
    if "match_result_by" in InputSpec.model_fields:  # cryosparc-tools 5.1 has this field; 5.0 ignores it
        assert {item.match_result_by for item in first.inputs.root.values()} == {"name_then_a_later_rule"}
    assert seconds < 20, f"reading the register took {seconds:.1f} s"
    # The models learned the values, so the next answer passes the strict check with no new work.
    assert JobRegister.model_validate(answer).specs[1].stability == "stability-of-a-later-release"


# ------------------------------------------------------------------ shapes that only made-up models have
class Leaf(BaseModel):
    mode: Literal["slow", "fast"] = "slow"
    marks: List[Literal["red", "blue"]] = []
    size: Union[int, Literal["all"]] = 1


class Leaves(RootModel):
    root: Dict[str, Leaf] = {}


class Circle(BaseModel):
    shape: Literal["circle"]
    radius: float = 1.0


class Square(BaseModel):
    shape: Literal["square"]
    side: float = 1.0


class Branch(BaseModel):
    name: str
    leaves: Leaves = Leaves()
    spare: Optional[Leaf] = None
    figure: Union[Circle, Square, None] = None


class Tree(BaseModel):
    branches: List[Branch] = []


@pytest.fixture
def made_up_models(monkeypatch):
    for model in (Leaf, Leaves, Circle, Square, Branch, Tree):
        monkeypatch.setitem(registry.REGISTERED_MODEL_CLASSES, f"Compat{model.__name__}", model)


def test_values_in_lists_dictionaries_and_optional_models_are_read(made_up_models):
    answer = {
        "branches": [
            {"name": "known", "leaves": {"a": {"mode": "fast", "marks": ["red"]}}},
            {
                "name": "new",
                "leaves": {"b": {"mode": "mode-of-a-later-release", "marks": ["blue", "mark-of-a-later-release"]}},
                "spare": {"mode": "second-mode-of-a-later-release"},
            },
        ]
    }
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        tree = api._decode_json_response(answer, ref("CompatTree"))

    known, new = tree.branches
    assert known.leaves.root["a"].mode == "fast"
    assert new.leaves.root["b"].mode == "mode-of-a-later-release"
    assert new.leaves.root["b"].marks == ["blue", "mark-of-a-later-release"]
    assert new.spare.mode == "second-mode-of-a-later-release"
    with pytest.raises(ValidationError):
        Leaf.model_validate({"mode": "a-value-nobody-sent"})


def test_a_value_that_is_also_wrong_as_a_number_still_fails(made_up_models):
    with pytest.raises(ValidationError, match="size"):
        api._decode_json_response({"branches": [{"name": "x", "spare": {"size": "most"}}]}, ref("CompatTree"))
    with pytest.raises(ValidationError):
        Leaf.model_validate({"size": "most"})


def test_a_value_that_selects_between_two_models_is_not_guessed(made_up_models):
    answer = {"branches": [{"name": "x", "figure": {"shape": "triangle"}}]}
    with pytest.raises(ValidationError, match="shape"):
        api._decode_json_response(answer, ref("CompatTree"))
    for model in (Circle, Square):
        with pytest.raises(ValidationError):
            model.model_validate({"shape": "triangle"})
    # A figure that one of the two models knows is still read as that model.
    tree = api._decode_json_response({"branches": [{"name": "x", "figure": {"shape": "square"}}]}, ref("CompatTree"))
    assert isinstance(tree.branches[0].figure, Square)


def test_nothing_is_learned_while_the_decoder_selects_between_models(made_up_models):
    schema = {"anyOf": [ref("CompatCircle"), ref("CompatSquare")]}
    assert isinstance(api._decode_json_response({"shape": "square"}, schema), Square)
    with pytest.raises(ValidationError):
        Circle.model_validate({"shape": "square"})
    # A value that neither model knows comes back as cryosparc-tools gives it without the guard: plain data.
    with pytest.warns(UserWarning, match="No union schemas matched"):
        assert api._decode_json_response({"shape": "hexagon"}, schema) == {"shape": "hexagon"}
    for model in (Circle, Square):
        with pytest.raises(ValidationError):
            model.model_validate({"shape": "hexagon"})
