import numpy as np

from core.gestures import Gesture
from core.smoothing import PointSmoother
from core.state_machine import Mode, StateMachine
from drawing.canvas import Canvas
from drawing.toolbar import Toolbar


def test_modes_follow_gestures_and_report_changes():
    sm = StateMachine()
    u = sm.update(None, 0.0)
    assert u.mode is Mode.NO_HAND and not u.changed
    u = sm.update(Gesture.POINT, 0.1)
    assert u.mode is Mode.DRAW and u.changed
    u = sm.update(Gesture.POINT, 0.2)
    assert not u.changed
    assert sm.update(Gesture.FIST, 0.3).mode is Mode.PAUSED
    assert sm.update(Gesture.TWO, 0.4).mode is Mode.SELECT
    assert sm.update(Gesture.OTHER, 0.5).mode is Mode.IDLE


def test_clear_requires_hold_and_fires_once():
    sm = StateMachine(clear_hold=1.0)
    assert not sm.update(Gesture.OPEN, 10.0).clear_now
    u = sm.update(Gesture.OPEN, 10.5)
    assert not u.clear_now and abs(u.clear_progress - 0.5) < 1e-9
    u = sm.update(Gesture.OPEN, 11.0)
    assert u.clear_now and u.clear_done
    u = sm.update(Gesture.OPEN, 12.0)
    assert not u.clear_now and u.clear_done          # still held: no second clear
    sm.update(Gesture.FIST, 12.1)
    assert not sm.update(Gesture.OPEN, 12.2).clear_now  # timer restarted


def test_short_open_palm_does_not_clear():
    sm = StateMachine(clear_hold=1.0)
    sm.update(Gesture.OPEN, 0.0)
    sm.update(Gesture.OPEN, 0.9)
    sm.update(Gesture.POINT, 0.95)
    assert not sm.update(Gesture.OPEN, 1.5).clear_now


def test_toolbar_selects_after_hover_time_only():
    tb = Toolbar(1280, hover_seconds=0.7)
    target = tb.buttons[3]
    point = ((target.x1 + target.x2) // 2, (target.y1 + target.y2) // 2)
    tb.hover(point, 0.0)
    tb.hover(point, 0.5)
    assert tb.selected == 0 and tb.hover_progress() > 0
    tb.hover(point, 0.75)
    assert tb.selected == 3


def test_toolbar_hover_is_tracked_per_hand():
    tb = Toolbar(1280, hover_seconds=0.7)
    a, b = tb.buttons[2], tb.buttons[5]
    pa = ((a.x1 + a.x2) // 2, (a.y1 + a.y2) // 2)
    pb = ((b.x1 + b.x2) // 2, (b.y1 + b.y2) // 2)
    tb.hover(pa, 0.0, key=0)
    tb.hover(pb, 0.3, key=1)
    tb.hover(pa, 0.5, key=0)
    tb.hover(pb, 0.6, key=1)        # hand 1 has only hovered 0.3 s
    assert tb.selected == 0
    tb.hover(pa, 0.75, key=0)       # hand 0 reaches 0.75 s
    assert tb.selected == 2


def test_toolbar_hover_resets_when_leaving_button():
    tb = Toolbar(1280, hover_seconds=0.7)
    b = tb.buttons[2]
    tb.hover((b.x1 + 5, b.y1 + 5), 0.0)
    tb.hover((640, 400), 0.5)            # moved off the toolbar
    tb.hover((b.x1 + 5, b.y1 + 5), 0.6)
    tb.hover((b.x1 + 5, b.y1 + 5), 1.0)  # only 0.4 s on the button
    assert tb.selected == 0


def test_eraser_is_last_button():
    tb = Toolbar(1280)
    tb.selected = len(tb.buttons) - 1
    assert tb.is_eraser and tb.color is None


def test_smoother_moves_partway_and_resets():
    s = PointSmoother(alpha=0.5)
    assert s.update((0, 0)) == (0, 0)
    assert s.update((100, 0)) == (50, 0)
    s.reset()
    assert s.update((100, 0)) == (100, 0)


def test_canvas_connects_points_until_pen_up():
    c = Canvas(200, 100)
    c.draw_to((20, 50), (0, 255, 0), 4)
    c.draw_to((80, 50), (0, 255, 0), 4)
    assert c.image[50, 50].any()                 # line between the two points
    c.pen_up()
    c.draw_to((180, 50), (0, 255, 0), 4)
    assert not c.image[50, 130].any()            # no line across the gap


def test_two_pens_do_not_connect_to_each_other():
    c = Canvas(300, 100)
    c.draw_to((20, 50), (0, 255, 0), 4, pen=0)
    c.draw_to((280, 50), (0, 255, 0), 4, pen=1)
    c.draw_to((40, 50), (0, 255, 0), 4, pen=0)
    c.draw_to((260, 50), (0, 255, 0), 4, pen=1)
    assert c.image[50, 30].any() and c.image[50, 270].any()
    assert not c.image[50, 150].any()           # nothing drawn between the two hands


def test_canvas_eraser_and_overlay():
    c = Canvas(100, 100)
    c.draw_to((50, 50), (0, 0, 255), 10)
    frame = np.full((100, 100, 3), 30, dtype=np.uint8)
    out = c.overlay(frame)
    assert tuple(out[50, 50]) == (0, 0, 255) and tuple(out[5, 5]) == (30, 30, 30)
    c.pen_up()
    c.draw_to((50, 50), None, 20)
    assert not c.image[50, 50].any()


def test_canvas_save_writes_png(tmp_path):
    c = Canvas(64, 48)
    c.draw_to((10, 10), (255, 0, 0), 4)
    path = c.save(tmp_path)
    assert path.exists() and path.suffix == ".png"
