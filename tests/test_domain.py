"""WH_DOMAIN system-prompt content assertions.

The WH_DOMAIN string is the agent's system prompt; these guard that load-bearing guidance
(view-grounding, rotation/re-pickability, plan self-evaluation, zoomable map, look-before-
answer) stays present.
"""
from wsa.agent import domain_prompt


def test_domain_documents_view_grounding():
    d = domain_prompt.WH_DOMAIN
    dl = d.lower()
    # (1a) trigger framing + (1b) bridge reframe + recipe
    assert "what is in front of you" in dl and "bridge" in dl
    assert "view.objects()" in d and "view.crop" in d and "view.bearing" in d
    # (1c) the hard "grounding ends in an id" rule
    assert "object_ids=[e.id]" in d


def test_domain_documents_move_heading_rotation():
    d = domain_prompt.WH_DOMAIN
    assert "heading=" in d                      # the rotation arg is taught
    assert "rotate" in d.lower() or "orient" in d.lower()
    # the staging guidance ties rotation to re-pickability
    dl = d.lower()
    assert "re-pickable" in dl and "pick_approaches" in d


def test_domain_nudges_plan_self_evaluation():
    """The agent is told to simulate/evaluate a multi-step plan before returning, and iterate."""
    d = domain_prompt.WH_DOMAIN
    dl = d.lower()
    assert "draft" in dl and "evaluate" in dl          # first plan is a draft; evaluate it
    assert "simulat" in dl                              # by simulating execution
    assert "iterate until" in dl                        # revise + loop until it holds up
    assert "checklist to tick" in dl                    # heuristics are prompts, not a metric
    # render-and-look strengthening: inspect the plan's spatial layout visually
    assert "see(topdown(scene, show=" in d and "look" in dl


def test_domain_documents_zoomable_map():
    d = domain_prompt.WH_DOMAIN
    assert "topdown(scene, within=" in d and "margin=" in d
    assert "zoom" in d.lower()


def test_domain_nudges_look_before_final_answer():
    """The agent is told to double-check its final answer and LOOK for visible facts it might miss."""
    dl = " ".join(domain_prompt.WH_DOMAIN.lower().split())           # normalize wrapping whitespace
    assert "first answer as a draft" in dl                 # answers, not just plans, get a re-check
    assert "missed" in dl and "look at it at least once" in dl
    assert "never state a confident verdict about a physical object you never looked at" in dl
    assert "fragile" in dl                                  # the visible-property example


def test_domain_nudges_staging_lane():
    """The agent is told to prefer a staging lane over scattered offload spots."""
    from wsa.agent import domain_prompt
    d = domain_prompt.WH_DOMAIN
    dl = d.lower()
    assert "scene.lane(" in d                       # the primitive is taught
    assert "pack=\"row\"" in d and "pack=\"queue\"" in d
    assert "lane" in dl and "scatter" in dl          # prefer a lane over scattering
    assert "field.fits(" in d                        # the fit/size pre-check


def test_domain_teaches_resubmit_cumulative_script():
    """The agent is told to keep ONE cumulative script and resubmit it (not re-derive each step)."""
    from wsa.agent import domain_prompt
    dl = domain_prompt.WH_DOMAIN.lower()
    assert "cumulative script" in dl and "resubmit" in dl
    assert "fresh python namespace" in dl          # the WHY (nothing persists)
    assert "prune" in dl                           # drop settled exploration / see() calls


def test_domain_teaches_typed_answers():
    from wsa.agent import domain_prompt
    d = domain_prompt.WH_DOMAIN
    assert "answer.value(" in d and "answer.verdict(" in d and "answer.place(" in d


def test_domain_prompt_explains_three_final_exits():
    p = domain_prompt.WH_DOMAIN
    assert "answer(...)" in p
    assert "clarify(" in p
    assert "unsatisfiable(" in p
    assert "FINAL STATUS DECISION" in p
    assert "Do not clarify just because language is imperfect" in p


def test_domain_prompt_keeps_determinate_negatives_as_answers():
    p = domain_prompt.WH_DOMAIN
    assert "determinate negative" in p
    assert "Nothing is directly ahead" in p
    assert "answer(" in p


def test_domain_prompt_forbids_proxy_substitution_for_missing_requested_class():
    p = domain_prompt.WH_DOMAIN
    assert "Do not substitute a proxy" in p
    assert "unsatisfiable(" in p


def test_domain_prompt_large_tie_uses_clarify_not_shortlist_status():
    p = domain_prompt.WH_DOMAIN
    assert "tie-breaker" in p
    assert "clarify(" in p
    assert "shortlist(" not in p


def test_domain_distinguishes_floor_amr_impossibility_from_rack_access_plan():
    p = domain_prompt.WH_DOMAIN + domain_prompt.EXAMPLES
    assert "floor-AMR" in p or "floor short-side" in p
    assert "rack access" in p or "rack-access" in p


def test_prompt_examples_do_not_quote_agent_eval_items():
    # The prompt may teach the PRINCIPLE an eval probes, but never the eval item itself:
    # no agent-eval query text and no agent-eval target id may appear verbatim.
    import re
    from evals.suites import SUITES

    p = domain_prompt.WH_DOMAIN + domain_prompt.EXAMPLES
    ids_in_prompt = set(re.findall(r"obj_\d+", p))
    for name, suite in SUITES.items():
        if name == "point_ask_resolve":       # deterministic: no agent, no prompt influence
            continue
        for item in suite.ITEMS:
            assert item.query not in p, f"{name}:{item.id} query is quoted in the prompt"
            if item.target:
                assert item.target not in ids_in_prompt, \
                    f"{name}:{item.id} target {item.target} appears in the prompt"


def test_prompt_teaches_plan_geometry_audit():
    p = domain_prompt.WH_DOMAIN + domain_prompt.EXAMPLES
    assert "plan_collisions" in p


def test_prompt_teaches_route_awareness_and_restart():
    body = (domain_prompt.WH_DOMAIN + domain_prompt.EXAMPLES).lower()   # case-insensitive: prompt may shout "START OVER"
    for hook in ("plan_routes", "pickable_from", "see(topdown", "start over", "self_blocked"):
        assert hook in body, f"prompt missing {hook!r}"


def test_prompt_teaches_ego_start_default():
    from wsa.agent.domain_prompt import WH_DOMAIN
    text = WH_DOMAIN
    assert "scene.amr" in text
    assert "scene.amr.view" in text                  # the live view is named
    assert "starting_at" in text                     # the adapt-to-a-named-start override
    # ego-start framed as an adaptable default, not an absolute
    assert "dock" in text                            # docks still discussed (adaptation)
    assert "\u2014" not in text            # no em-dashes (escaped, not a literal char)


def test_prompt_shows_no_dock_delivery_end():
    from wsa.agent.domain_prompt import WH_DOMAIN
    text = WH_DOMAIN.lower()
    assert "re-pick" in text or "ready to drive off" in text


def test_prompt_restores_staged_units_to_a_slot_not_exact_cm():
    # A staged blocker goes BACK into storage (a slot), at or near origin, never left loose in the
    # open, but without chasing the exact-original centimetre. The old license to skip restoring
    # ("not the most-restored one" / "do not follow a fixed restore-or-not rule") must be gone.
    from wsa.agent.domain_prompt import WH_DOMAIN
    dl = " ".join(WH_DOMAIN.lower().split())              # normalize line-wrapping whitespace
    assert "the judgment is where it goes back, not whether" in dl   # restored: WHERE, not WHETHER
    assert "exact-original centimetre" in dl                         # ... but not to the exact cm
    assert "belongs in a slot" in dl                                 # not left loose in the open/lane
    assert "restore-or-not" not in dl and "most-restored" not in dl  # skip-restore license removed


def test_prompt_pick_terminal_and_investigate_long_drives():
    from wsa.agent.domain_prompt import WH_DOMAIN
    dl = " ".join(WH_DOMAIN.lower().split())
    # a pick is terminal (enforced), park via move -> restore -> re-pick LAST
    assert "a pick is terminal" in dl
    assert "raises if you act after a pick" in dl
    assert "on open floor nearby" in dl
    assert "restore the blockers into their slots" in dl
    # long drives are investigated, not rationalized; checks are fallible, inspect visually
    assert "fallible aids" in dl
    assert "far longer than the task warrants" in dl
    assert "render the whole drive" in dl
    # the old impossible ordering (pick, then restore) is gone
    assert "pick; restore" not in dl and "then pick it" not in dl


def test_prompt_stages_the_nearest_open_floor():
    # stage a blocker a step aside (near= its own cell), not hauled to another corridor
    from wsa.agent.domain_prompt import WH_DOMAIN
    dl = " ".join(WH_DOMAIN.lower().split())
    assert "the nearest open floor wins" in dl
    assert "a step aside beats a haul" in dl


def test_prompt_restacks_buried_units_not_scatter():
    # a retrieved base's stacked units re-form the column (one shorter), not scattered on the floor
    from wsa.agent.domain_prompt import WH_DOMAIN
    dl = " ".join(WH_DOMAIN.lower().split())
    assert "re-stacked at the target's slot" in dl
    assert "retrieving the base does not erase the column" in dl


def test_prompt_staging_clears_upcoming_routes_but_stays_near():
    # any load set down (blocker or parked target) clears the routes still ahead, yet stays near
    from wsa.agent.domain_prompt import WH_DOMAIN
    dl = " ".join(WH_DOMAIN.lower().split())
    assert "off the lane each restore drives back into the slot" in dl  # park not on the restore's lane
    assert "not automatically a clear one" in dl                # nearest + re-pickable is not enough, verify
    assert "route still ahead of you" in dl                     # ... nor block any upcoming restore/re-pick
    assert "a step aside, not a haul away" in dl                # ... but the balance: stay near, don't flee
