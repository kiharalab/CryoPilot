// Run with `npm test`: the modeling transcript as a tree of steps (CryoPilot 0.6.0
// events with `parent`), and sessions from before 0.6.0 as the flat list they were.
import { test } from 'node:test'
import assert from 'node:assert/strict'
import { buildModelingBlocks, pendingStep, plainFirstLine, runningLabel, stabilize } from './transcriptModel.js'

let nextId = 1
const at = (id) => new Date(Date.UTC(2026, 11, 1, 10, 0, id)).toISOString()
function ev(kind, payload) {
  const id = nextId++
  return { id, kind, created_at: at(id), payload }
}
const call = (name, callId, args, parent) => ev('tool_call', { name, call_id: callId, arguments: args, ...(parent ? { parent } : {}) })
const output = (name, callId, text, { parent, ok = true, images = [] } = {}) =>
  ev('tool_output', { name, call_id: callId, text, images, ok, ...(parent ? { parent } : {}) })
const codeOut = (fields) => JSON.stringify({ ok: true, stdout: '', stderr: '', ...fields })

/** Steps of a block list, folded runs included. */
function steps(blocks) {
  return blocks.flatMap((block) => (block.type === 'step' ? [block.step] : block.type === 'group' ? block.entries.filter((e) => e.type === 'step').map((e) => e.step) : []))
}

// ------------------------------------------------------------ old session
// Events of a session from before 0.6.0: no parent, the old tool names, string arguments.
function oldSession() {
  nextId = 1
  return [
    ev('user', { text: 'Build a model.\n\nInputs:\n- Density map: workspaces/p/data/a.mrc (3.1 Å)' }),
    ev('reasoning', { text: '**Checking inputs**\n\nLook at the map first.' }),
    call('bash', 'c1', '{"command": "ls data"}'),
    output('bash', 'c1', 'a.mrc'),
    call('read_file', 'c2', { path: 'workspaces/p/notes.txt' }),
    output('read_file', 'c2', 'notes'),
    call('edit_model', 'c3', '{"model_path": "workspaces/p/m.pdb", "output_path": "workspaces/p/m2.pdb", "operations_json": "[]"}'),
    output('edit_model', 'c3', 'An error occurred while running the tool. Please try again. Error: bad op'),
    call('run_daq', 'c4', { model_path: 'workspaces/p/m.pdb', map_path: 'workspaces/p/data/a.mrc', output_dir: 'workspaces/p/outputs/daq' }),
    output('run_daq', 'c4', '{"ok": true}', { images: ['data:image/png;base64,AAAA', 'data:image/png;base64,BBBB'] }),
    ev('answer', { text: 'The model scores well.' }),
    ev('user', { text: 'Refine it.' }),
    call('refine_phenix', 'c5', { model_path: 'workspaces/p/m.pdb' }),
    ev('error', { message: 'The agent stopped.' }),
  ].map((event) => {
    // Old events never had `ok`.
    delete event.payload.ok
    return event
  })
}

test('an old flat session builds the blocks it always did', () => {
  const { blocks, userCount, lastUserAt } = buildModelingBlocks(oldSession())
  assert.deepEqual(
    blocks.map((block) => `${block.type}:${block.key}`),
    ['user:u-1', 'group:g-r-2', 'step:s-9', 'prose:a-11', 'user:u-12', 'step:s-13', 'notice:n-14'],
  )
  assert.equal(userCount, 2)
  assert.equal(lastUserAt, at(12))
  assert.deepEqual(blocks[0].inputs, [{ label: 'Density map', path: 'workspaces/p/data/a.mrc', detail: '3.1 Å' }])
  const group = blocks[1]
  assert.equal(group.stepCount, 3)
  assert.deepEqual(group.entries.map((entry) => entry.type), ['thought', 'step', 'step', 'step'])
  const [bash, read, edit] = steps([group])
  assert.deepEqual(bash.args, { command: 'ls data' })
  assert.equal(bash.outcome, 'ok')
  assert.equal(bash.result.text, 'a.mrc')
  assert.equal(read.args.path, 'workspaces/p/notes.txt')
  assert.equal(edit.outcome, 'error')
  assert.equal(edit.args.operations_json, '[]')
  const daq = blocks[2].step
  assert.deepEqual(
    daq.images.map((image) => image.caption),
    ['run daq 1', 'run daq 2'],
  )
  for (const step of [bash, read, edit, daq, blocks[5].step]) {
    assert.equal(step.agent, 'modeling')
    assert.equal(step.parentCallId, null)
    assert.equal(step.depth, 0)
    assert.deepEqual(step.children, [])
  }
  assert.equal(blocks[5].step.result, null)
  // The last block is the error notice, so nothing is under way.
  assert.equal(pendingStep(blocks), null)
})

// ------------------------------------------------------------- code steps
function codeSession() {
  nextId = 1
  return [
    ev('user', { text: 'Score the model.' }),
    ev('reasoning', { text: 'Run DAQ, then trim.' }),
    ev('answer', { text: 'I will score the model first.' }),
    call('run_code', 'k1', { code: '# Score and trim the model\nr = run_daq("m.pdb", "a.mrc")\ntrim_regions("m.pdb", "m.pdb", ["A:1-5"])' }),
    call('run_daq', 'f1', { model_path: 'm.pdb', map_path: 'a.mrc', output_dir: 'outputs/daq' }, 'k1'),
    output('run_daq', 'f1', JSON.stringify({ ok: true, scoreTable: 'outputs/daq/candidate_001/daq_scores.csv' }), {
      parent: 'k1',
      images: ['data:image/png;base64,PLOT1', 'data:image/png;base64,PLOT2'],
    }),
    call('trim_regions', 'f2', { model_path: 'm.pdb', output_path: 'm.pdb', regions: ['A:1-5'], reason: '' }, 'k1'),
    output('trim_regions', 'f2', 'output_path must differ from model_path', { parent: 'k1', ok: false }),
    output('run_code', 'k1', codeOut({ ok: false, stdout: 'scored\n', traceback: 'Traceback ...\nToolError: output_path must differ' }), {
      images: ['data:image/png;base64,PLOT1'],
    }),
  ]
}

test('a run_code step holds the function steps it ran, one of them failed', () => {
  const { blocks } = buildModelingBlocks(codeSession())
  assert.deepEqual(blocks.map((block) => block.type), ['user', 'thought', 'prose', 'step'])
  const code = blocks[3].step
  assert.equal(code.name, 'run_code')
  assert.equal(code.outcome, 'error')
  assert.equal(code.result.stdout, 'scored\n')
  assert.match(code.result.traceback, /ToolError/)
  assert.equal(code.result.text, undefined)
  assert.equal(code.args.code.split('\n')[0], '# Score and trim the model')
  // The image the code step passed on is the run_daq plot, shown there only.
  assert.deepEqual(code.images, [])

  assert.deepEqual(code.children.map((block) => block.type), ['step', 'step'])
  const [daq, trim] = steps(code.children)
  assert.equal(daq.name, 'run_daq')
  assert.equal(daq.outcome, 'ok')
  assert.equal(daq.parentCallId, 'k1')
  assert.equal(daq.depth, 0)
  assert.deepEqual(daq.images.map((image) => [image.src, image.caption]), [
    ['data:image/png;base64,PLOT1', 'run daq 1'],
    ['data:image/png;base64,PLOT2', 'run daq 2'],
  ])
  assert.equal(trim.name, 'trim_regions')
  assert.equal(trim.outcome, 'error')
  assert.deepEqual(trim.args.regions, ['A:1-5'])
  assert.equal(trim.result.text, 'output_path must differ from model_path')
})

test('a code step stopped by the user reads as interrupted', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([
    call('run_code', 'k1', { code: 'wait_for_cryozeta("job")' }),
    output('run_code', 'k1', JSON.stringify({ ok: false, interrupted: true, error: 'Interrupted' }), { ok: false }),
  ])
  assert.equal(blocks[0].step.outcome, 'interrupted')
})

test('a code step output that is not JSON stays plain text', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([call('run_code', 'k1', { code: 'print(1)' }), output('run_code', 'k1', 'Interrupted by the user')])
  assert.equal(blocks[0].step.result.text, 'Interrupted by the user')
  assert.equal(blocks[0].step.outcome, 'ok')
})

test('images on a function step get captions from the step', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([
    call('run_code', 'k1', { code: 'view("renders/front.png")\nrender_map_model("m.pdb", "a.mrc")' }),
    call('view', 'f1', { path: 'renders/front.png', caption: '' }, 'k1'),
    output('view', 'f1', '{"path": "renders/front.png"}', { parent: 'k1', images: ['data:image/png;base64,FRONT'] }),
    call('render_map_model', 'f2', { model_path: 'm.pdb', map_path: 'a.mrc' }, 'k1'),
    output('render_map_model', 'f2', '{}', { parent: 'k1', images: ['data:image/png;base64,A', 'data:image/png;base64,B'] }),
    output('run_code', 'k1', codeOut({})),
  ])
  const [view, render] = steps(blocks[0].step.children)
  assert.deepEqual(view.images, [{ src: 'data:image/png;base64,FRONT', caption: 'front.png', description: '' }])
  assert.deepEqual(render.images.map((image) => image.caption), ['render map model 1', 'render map model 2'])
})

test('three plain function steps fold into one row inside the code step', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([
    call('run_code', 'k1', { code: 'for f in files: sh(f"ls {f}")' }),
    call('sh', 'f1', { command: 'ls a' }, 'k1'),
    output('sh', 'f1', '{"returncode": 0}', { parent: 'k1' }),
    call('sh', 'f2', { command: 'ls b' }, 'k1'),
    output('sh', 'f2', '{"returncode": 0}', { parent: 'k1' }),
    call('map_info', 'f3', { map_path: 'a.mrc' }, 'k1'),
    output('map_info', 'f3', '{"grid": [64, 64, 64]}', { parent: 'k1' }),
    output('run_code', 'k1', codeOut({})),
  ])
  assert.deepEqual(blocks[0].step.children.map((block) => block.type), ['group'])
  assert.equal(blocks[0].step.children[0].stepCount, 3)
})

// --------------------------------------------------------------- sub-agents
function subAgentSession({ finished = true } = {}) {
  nextId = 1
  const events = [
    ev('user', { text: 'Check both hands.' }),
    call('run_code', 'k1', { code: 'report = rlm("Compare the hands")' }),
    call('rlm', 'r1', { task: 'Compare the map hands with DAQ.' }, 'k1'),
    ev('reasoning', { text: 'Score both hands.', parent: 'r1' }),
    call('run_code', 'k2', { code: 'compare_map_hands(...)\nrlm("Check chain B")' }, 'r1'),
    call('compare_map_hands', 'f1', { original_scores_path: 'a.csv', flipped_scores_path: 'b.csv' }, 'k2'),
    output('compare_map_hands', 'f1', '{"preferred": "original"}', { parent: 'k2' }),
    call('rlm', 'r2', { task: 'Check chain B.' }, 'k2'),
    call('run_code', 'k3', { code: 'run_daq("b.pdb", "a.mrc")' }, 'r2'),
    call('run_daq', 'f2', { model_path: 'b.pdb', map_path: 'a.mrc' }, 'k3'),
  ]
  if (!finished) return events
  return [
    ...events,
    output('run_daq', 'f2', '{"ok": true}', { parent: 'k3' }),
    output('run_code', 'k3', codeOut({}), { parent: 'r2' }),
    ev('answer', { text: 'Chain B fits.', parent: 'r2' }),
    output('rlm', 'r2', 'Chain B fits.', { parent: 'k2' }),
    output('run_code', 'k2', codeOut({}), { parent: 'r1' }),
    ev('answer', { text: 'The original hand is right.', parent: 'r1' }),
    output('rlm', 'r1', 'The original hand is right.', { parent: 'k1' }),
    output('run_code', 'k1', codeOut({})),
    ev('answer', { text: 'The original hand is right.' }),
  ]
}

test('an rlm step holds its sub-agent, which runs code and starts a second sub-agent', () => {
  const { blocks } = buildModelingBlocks(subAgentSession())
  assert.deepEqual(blocks.map((block) => block.type), ['user', 'step', 'prose'])
  const code = blocks[1].step
  const [rlm] = steps(code.children)
  assert.equal(rlm.name, 'rlm')
  assert.equal(rlm.args.task, 'Compare the map hands with DAQ.')
  assert.equal(rlm.result.text, 'The original hand is right.')
  assert.equal(rlm.depth, 0)
  assert.deepEqual(rlm.children.map((block) => block.type), ['thought', 'step', 'prose'])

  const childCode = rlm.children[1].step
  assert.equal(childCode.name, 'run_code')
  assert.equal(childCode.depth, 1)
  assert.equal(childCode.parentCallId, 'r1')
  const [hands, rlm2] = steps(childCode.children)
  assert.equal(hands.name, 'compare_map_hands')
  assert.equal(hands.depth, 1)
  assert.equal(rlm2.name, 'rlm')
  assert.equal(rlm2.result.text, 'Chain B fits.')

  const grandCode = rlm2.children[0].step
  assert.equal(grandCode.depth, 2)
  const [daq] = steps(grandCode.children)
  assert.equal(daq.name, 'run_daq')
  assert.equal(daq.depth, 2)
  assert.equal(daq.parentCallId, 'k3')
  assert.equal(pendingStep(blocks), null)
})

test('an event whose parent is unknown goes to the top level', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([call('run_daq', 'f1', { model_path: 'm.pdb' }, 'gone'), output('run_daq', 'f1', '{}', { parent: 'gone' })])
  assert.equal(blocks.length, 1)
  assert.equal(blocks[0].step.outcome, 'ok')
})

// ------------------------------------------------------------- running steps
test('the running step is the innermost one at each level', () => {
  nextId = 1
  // A code step that has started nothing yet.
  let events = [ev('user', { text: 'Go.' }), call('run_code', 'k1', { code: 'run_daq("m.pdb", "a.mrc")' })]
  let step = pendingStep(buildModelingBlocks(events).blocks)
  assert.equal(step.callId, 'k1')
  assert.equal(runningLabel(step), 'Running Python')

  // A function step inside it.
  events = [...events, call('run_daq', 'f1', { model_path: 'm.pdb' }, 'k1')]
  step = pendingStep(buildModelingBlocks(events).blocks)
  assert.equal(step.callId, 'f1')
  assert.equal(runningLabel(step), 'Running run_daq')

  // The function step finished; the code step still runs.
  events = [...events, output('run_daq', 'f1', '{}', { parent: 'k1' })]
  assert.equal(pendingStep(buildModelingBlocks(events).blocks).callId, 'k1')

  // Two sub-agents deep, a function step of the second sub-agent's code.
  step = pendingStep(buildModelingBlocks(subAgentSession({ finished: false })).blocks)
  assert.equal(step.callId, 'f2')
  assert.equal(runningLabel(step), 'Sub-agent: running run_daq')

  // A sub-agent between steps: the sub-agent itself, waiting for the model.
  const waiting = subAgentSession({ finished: false }).slice(0, 4)
  step = pendingStep(buildModelingBlocks(waiting).blocks)
  assert.equal(step.callId, 'r1')
  assert.equal(runningLabel(step), 'Sub-agent: waiting for the model')

  // A sub-agent's code step with nothing started in it.
  const childCode = subAgentSession({ finished: false }).slice(0, 5)
  step = pendingStep(buildModelingBlocks(childCode).blocks)
  assert.equal(step.callId, 'k2')
  assert.equal(runningLabel(step), 'Sub-agent: running Python')
})

// ---------------------------------------------------------------- stability
test('stabilize keeps blocks that did not change and replaces those that did', () => {
  const all = subAgentSession()
  // Up to the second sub-agent's run_daq call: nothing below it has finished.
  const cut = all.findIndex((event) => event.kind === 'tool_output' && event.payload.call_id === 'f2')
  const first = stabilize(buildModelingBlocks(all.slice(0, cut)).blocks)
  const again = stabilize(buildModelingBlocks(all.slice(0, cut)).blocks, first.cache)
  assert.equal(again.blocks.length, first.blocks.length)
  again.blocks.forEach((block, index) => assert.equal(block, first.blocks[index]))

  // A step three levels down gets its output: the top-level code step changes, the message does not.
  const next = stabilize(buildModelingBlocks(all.slice(0, cut + 1)).blocks, again.cache)
  assert.equal(next.blocks[0], first.blocks[0])
  assert.notEqual(next.blocks[1], first.blocks[1])
  const daq = steps(steps(steps(steps(next.blocks[1].step.children)[0].children)[0].children)[1].children[0].step.children)[0]
  assert.equal(daq.callId, 'f2')
  assert.equal(daq.outcome, 'ok')

  // A new block at the end leaves the earlier ones alone.
  const old = stabilize(buildModelingBlocks(oldSession()).blocks)
  const grown = stabilize(buildModelingBlocks([...oldSession(), ev('user', { text: 'More.' })]).blocks, old.cache)
  old.blocks.forEach((block, index) => assert.equal(grown.blocks[index], block))
  assert.equal(grown.blocks.length, old.blocks.length + 1)
})

// -------------------------------------------------------------------- Stop
test('a repeated output for a call keeps the first result, at every depth', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([
    ev('user', { text: 'Go.' }),
    call('run_code', 'c1', { code: 'rlm("check")' }),
    call('rlm', 'r1', { task: 'Check.' }, 'c1'),
    call('run_code', 'c2', { code: 'run_daq("m.pdb", "a.mrc")' }, 'r1'),
    call('run_daq', 's1', { model_path: 'm.pdb' }, 'c2'),
    output('run_daq', 's1', '{"scoreTable": "outputs/daq/x.csv"}', { parent: 'c2' }),
    output('run_daq', 's1', 'Stopped by the user.', { parent: 'c2', ok: false }),
    output('run_code', 'c2', 'Stopped by the user.', { parent: 'r1', ok: false }),
    output('run_code', 'c2', 'Stopped by the user.', { parent: 'r1', ok: false }),
    output('rlm', 'r1', 'This step did not finish.', { parent: 'c1', ok: false }),
    output('run_code', 'c1', 'Stopped by the user.', { ok: false }),
    output('run_code', 'c1', 'Stopped by the user.', { ok: false }),
    // An output whose call was never recorded still shows as a step.
    output('run_daq', 'lost', '{}'),
  ])
  assert.deepEqual(blocks.map((block) => block.type), ['user', 'step', 'step'])
  const code = blocks[1].step
  const [rlm] = steps(code.children)
  const [childCode] = steps(rlm.children)
  const [daq] = steps(childCode.children)
  assert.equal(steps(rlm.children).length, 1)
  assert.equal(steps(childCode.children).length, 1)
  assert.equal(daq.outcome, 'ok')
  assert.equal(daq.result.text, '{"scoreTable": "outputs/daq/x.csv"}')
  assert.equal(blocks[2].step.callId, 'lost')
})

test('steps cut short by Stop read as interrupted, and so do the steps around them', () => {
  nextId = 1
  const { blocks } = buildModelingBlocks([
    call('run_code', 'c1', { code: 'refine_phenix("m.pdb", "a.mrc", 3.1)\nrlm("check")' }),
    call('refine_phenix', 's1', { model_path: 'm.pdb' }, 'c1'),
    output('refine_phenix', 's1', 'Stopped by the user.', { parent: 'c1', ok: false }),
    output('run_code', 'c1', codeOut({ ok: false, traceback: 'KeyboardInterrupt' }), { ok: false }),
    call('run_code', 'c2', { code: 'rlm("check")' }),
    call('rlm', 'r1', { task: 'Check.' }, 'c2'),
    call('run_code', 'c3', { code: 'sh("sleep 100")' }, 'r1'),
    output('run_code', 'c3', JSON.stringify({ ok: false, interrupted: true }), { parent: 'r1', ok: false }),
    output('rlm', 'r1', 'Interrupted while working.', { parent: 'c2', ok: false }),
    output('run_code', 'c2', 'This step did not finish.', { ok: false }),
    call('run_code', 'c4', { code: 'raise ValueError()' }),
    output('run_code', 'c4', codeOut({ ok: false, traceback: 'ValueError' }), { ok: false }),
  ])
  const [first, second, third] = steps(blocks)
  assert.equal(steps(first.children)[0].outcome, 'interrupted')
  assert.equal(first.outcome, 'interrupted')
  const rlm = steps(second.children)[0]
  assert.equal(steps(rlm.children)[0].outcome, 'interrupted')
  assert.equal(rlm.outcome, 'interrupted')
  assert.equal(second.outcome, 'interrupted')
  // A real error stays an error.
  assert.equal(third.outcome, 'error')
})

// ---------------------------------------------------------------- summaries
test('one-line summaries keep underscores in paths and names, and drop real emphasis', () => {
  assert.equal(plainFirstLine('For comparison see `outputs/candidate_2.cif`.'), 'For comparison see outputs/candidate_2.cif.')
  assert.equal(plainFirstLine('Ran residue_support on outputs/refine_1/model_refined.pdb'), 'Ran residue_support on outputs/refine_1/model_refined.pdb')
  assert.equal(plainFirstLine('\n## **Result**: the _original_ hand, *clearly*, __best__ fit'), 'Result: the original hand, clearly, best fit')
  assert.equal(plainFirstLine('> * `daq_scores.csv` has a_b and 2*3*4'), 'daq_scores.csv has a_b and 2*3*4')
  assert.equal(plainFirstLine('\n\n'), '')
})
