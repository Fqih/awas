import pytest

from awas.scheduler import CameraState, SchedulerConfig, pick, score

CFG = SchedulerConfig()


def cam(cam_id, age=0.0, motion=0.0, drone=False, other=False, conf=0.0):
    return CameraState(cam_id, age, motion, drone, other, conf)


def test_pick_empty_returns_none():
    assert pick([], CFG) is None


def test_single_camera_is_always_picked():
    assert pick([cam("a")], CFG) == "a"


def test_never_run_camera_has_finite_score_and_wins():
    assert score(cam("a", age=float("inf")), CFG) == pytest.approx(2.0)
    assert pick([cam("a", age=float("inf")), cam("b", age=1.0)], CFG) == "a"


def test_score_adds_all_terms():
    s = cam("a", age=2.0, motion=1.0, drone=True, other=True, conf=1.0)
    assert score(s, CFG) == pytest.approx(3.0 + 1.0 + 1.5 + 0.5 + 2.0)


def test_drone_camera_beats_idle_camera():
    states = [cam("a", age=0.3), cam("b", age=0.3, drone=True, conf=0.9)]
    assert pick(states, CFG) == "b"


def test_motion_beats_quiet_camera():
    assert pick([cam("a", age=0.1), cam("b", age=0.1, motion=0.8)], CFG) == "b"


def test_starved_camera_is_forced_even_when_drone_camera_scores_higher():
    states = [cam("drone", age=0.05, drone=True, conf=0.9), cam("idle", age=5.1)]
    assert pick(states, CFG) == "idle"


def test_oldest_starved_camera_goes_first():
    assert pick([cam("a", age=6.0), cam("b", age=9.0)], CFG) == "b"


def test_overdue_active_cameras_share_slots_oldest_first():
    states = [
        cam("a", age=0.3, drone=True, conf=0.9),
        cam("b", age=0.5, drone=True, conf=0.5),
    ]
    assert pick(states, CFG) == "b"


def test_active_camera_not_yet_due_still_wins_on_score():
    states = [cam("a", age=0.05, drone=True, conf=0.9), cam("b", age=0.1)]
    assert pick(states, CFG) == "a"


def test_all_idle_cameras_rotate_by_age():
    states = [cam("a", age=1.0), cam("b", age=2.0), cam("c", age=0.5)]
    assert pick(states, CFG) == "b"


@pytest.mark.parametrize("field", ["age_cap", "max_idle", "track_min_hz"])
def test_config_rejects_non_positive_values(field):
    with pytest.raises(ValueError):
        SchedulerConfig(**{field: 0})


def test_bird_track_cameras_do_not_preempt_a_motion_camera():
    states = [
        cam("a", age=0.3, other=True),
        cam("b", age=0.3, other=True),
        cam("c", age=0.3, motion=1.0),
    ]
    assert pick(states, CFG) == "c"


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_config_rejects_non_finite_values(value):
    with pytest.raises(ValueError):
        SchedulerConfig(w_age=value)
