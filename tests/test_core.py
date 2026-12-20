import json
import threading
from collections import Counter
from itertools import pairwise

import pytest

from awas.core import adjust_budget
from tests.engine_fakes import RecordingNotifier, make_rig
from tests.fakes import wait_for

CAMS = ("cam0", "cam1", "cam2")


def run_sim(engine, seconds=60, hz=10):
    period = 1.0 / hz
    return [(i * period, engine.step(i * period)) for i in range(int(seconds * hz))]


def counts(picks):
    return Counter(p for _, p in picks if p)


def max_gap(picks, cam):
    times = [t for t, p in picks if p == cam]
    return max(b - a for a, b in pairwise(times))


def test_drone_camera_gets_at_least_twice_the_rate_and_nobody_starves():
    picks = run_sim(make_rig(drone_values={1}).engine)
    c = counts(picks)
    assert c["cam1"] >= 2 * c["cam0"]
    assert c["cam1"] >= 2 * c["cam2"]
    for cam in CAMS:
        assert max_gap(picks, cam) <= 5.0 + 0.5


def test_motion_camera_beats_quiet_cameras_without_starving_them():
    picks = run_sim(make_rig(motions={1: 0.8}).engine)
    c = counts(picks)
    assert c["cam1"] >= 2 * c["cam0"]
    for cam in CAMS:
        assert max_gap(picks, cam) <= 5.5


def test_all_idle_cameras_rotate_evenly():
    picks = run_sim(make_rig().engine, seconds=10)
    for cam in CAMS:
        assert max_gap(picks, cam) <= 0.5


def test_single_camera_is_picked_every_tick():
    picks = run_sim(make_rig(values=(0,)).engine, seconds=5)
    assert {p for _, p in picks} == {"cam0"}


def test_offline_camera_is_skipped_and_others_continue():
    rig = make_rig(online={1: False})
    picks = run_sim(rig.engine, seconds=10)
    assert "cam1" not in {p for _, p in picks}
    assert {"cam0", "cam2"} <= {p for _, p in picks}
    assert rig.engine.snapshot()["cameras"][1]["online"] is False


def test_all_cameras_offline_returns_none():
    rig = make_rig(values=(0, 1), online={0: False, 1: False})
    assert rig.engine.step(0.0) is None


def test_camera_that_comes_back_is_picked_again():
    rig = make_rig(online={1: False})
    run_sim(rig.engine, seconds=2)
    rig.sources["cam1"].online = True
    assert "cam1" in {rig.engine.step(2.0 + i * 0.1) for i in range(5)}


def test_detector_failure_is_contained_and_does_not_starve_others():
    rig = make_rig(raise_values={1})
    picks = run_sim(rig.engine)
    assert {"cam0", "cam2"} <= {p for _, p in picks}
    assert rig.engine.snapshot()["cameras"][1]["errors"] >= 1
    for cam in CAMS:
        assert max_gap(picks, cam) <= 5.5


def test_confirmed_drone_raises_one_alert_with_photo_and_event():
    rig = make_rig(values=(0,), drone_values={0})
    for i in range(6):
        rig.engine.step(i * 0.1)
    assert len(rig.notifier.sent) == 1
    text, photo = rig.notifier.sent[0]
    assert "cam0" in text and "Drone" in text
    assert photo.startswith(b"\xff\xd8")
    events = rig.store.recent()
    assert len(events) == 1 and events[0]["class_name"] == "Drone"


def test_no_alert_before_confirmation():
    rig = make_rig(values=(0,), drone_values={0}, confirm_hits=3)
    rig.engine.step(0.0)
    rig.engine.step(0.1)
    assert rig.notifier.sent == []


class ExplodingNotifier(RecordingNotifier):
    def submit(self, text, photo_jpeg):
        raise RuntimeError("telegram down")


def test_notifier_failure_does_not_break_the_step():
    rig = make_rig(values=(0,), drone_values={0}, confirm_hits=1, notifier=ExplodingNotifier())
    assert rig.engine.step(0.0) == "cam0"
    assert len(rig.store.recent()) == 1


def test_snapshot_is_json_serializable_and_reports_focus():
    now = [0.0]
    rig = make_rig(drone_values={1}, clock=lambda: now[0])
    before = rig.engine.snapshot()
    assert before["focus"] is None
    assert all(c["age"] is None and c["inferences"] == 0 for c in before["cameras"])
    for i in range(5):
        now[0] = i * 0.1
        rig.engine.step()
    snap = rig.engine.snapshot()
    json.dumps(snap)
    assert snap["focus"] in CAMS
    assert snap["budget_hz"] == 10.0
    assert sum(c["inferences"] for c in snap["cameras"]) == 5


def test_snapshot_lists_drone_tracks_with_class_names():
    rig = make_rig(values=(0,), drone_values={0})
    rig.engine.step(0.0)
    cam = rig.engine.snapshot()["cameras"][0]
    assert cam["drone"] is True
    assert cam["tracks"][0]["class"] == "Drone"


def test_render_jpeg_and_has_camera():
    rig = make_rig(values=(0, 1), online={1: False})
    assert rig.engine.has_camera("cam0") and not rig.engine.has_camera("nope")
    assert rig.engine.render_jpeg("cam0").startswith(b"\xff\xd8")
    assert rig.engine.render_jpeg("cam1") is None


def test_background_loop_runs_and_can_restart():
    rig = make_rig(values=(0,), budget_hz=200.0)
    rig.engine.start()
    try:
        assert wait_for(lambda: rig.engine.snapshot()["cameras"][0]["inferences"] > 0)
        assert rig.engine.running
    finally:
        rig.engine.stop()
    assert not rig.engine.running
    rig.engine.start()
    try:
        assert rig.engine.running
    finally:
        rig.engine.close()
    assert rig.notifier.closed


def test_unconfirmed_drone_detections_attract_attention():
    picks = run_sim(make_rig(drone_values={1}, silent={1}).engine, seconds=20)
    c = counts(picks)
    assert c["cam1"] >= 2 * c["cam0"] and c["cam1"] >= 2 * c["cam2"]


def test_two_bird_cameras_do_not_starve_a_motion_camera():
    picks = run_sim(make_rig(other_values={0, 1}, motions={2: 1.0}).engine, seconds=30)
    c = counts(picks)
    assert c["cam2"] >= 2 * c["cam0"] and c["cam2"] >= 2 * c["cam1"]
    assert max_gap(picks, "cam2") <= 1.0


def test_same_frame_is_never_inferred_twice():
    rig = make_rig(values=(0,))
    rig.sources["cam0"].auto = False
    assert rig.engine.step(0.0) == "cam0"
    assert rig.engine.step(0.1) is None
    rig.sources["cam0"].ts += 1.0
    assert rig.engine.step(0.2) == "cam0"


def test_concurrent_start_runs_one_engine_loop_and_starts_sources_once():
    rig = make_rig(values=(0,), budget_hz=50.0)
    barrier = threading.Barrier(8)

    def go():
        barrier.wait()
        rig.engine.start()

    threads = [threading.Thread(target=go) for _ in range(8)]
    [th.start() for th in threads]
    [th.join() for th in threads]
    try:
        assert rig.sources["cam0"].starts == 1
        assert len([th for th in threading.enumerate() if th.name == "engine"]) == 1
    finally:
        rig.engine.close()


def test_adjust_budget_lowers_holds_and_recovers_slowly():
    assert adjust_budget(10.0, 10.0, 0.095) < 10.0
    assert adjust_budget(10.0, 10.0, 0.07) == 10.0
    assert adjust_budget(5.0, 10.0, 0.01) == pytest.approx(5.5)
    assert adjust_budget(9.5, 10.0, 0.001) == 10.0
    assert adjust_budget(1.0, 10.0, 50.0) >= 0.5


def test_budget_is_lowered_when_steps_overrun_the_period():
    rig = make_rig(values=(0,), budget_hz=200.0, detector_delay=0.03)
    rig.engine.start()
    try:
        assert wait_for(lambda: rig.engine.snapshot()["budget_hz"] < 100, timeout=3)
    finally:
        rig.engine.close()
