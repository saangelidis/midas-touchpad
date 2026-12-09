import evdev
from evdev import ecodes
import select

def initTouchpad():
    """
    Returns touchpad object and its bounds.
    """
    # Touchpad event number 
    device = evdev.InputDevice('/dev/input/event12')
    # Store hardware min/max bounds as variables
    abs_x = device.absinfo(ecodes.ABS_X)
    abs_y = device.absinfo(ecodes.ABS_Y)

    MIN_X = abs_x.min
    MAX_X = abs_x.max
    MIN_Y = abs_y.min
    MAX_Y = abs_y.max

    bounds = ((MIN_X, MAX_X), (MIN_Y, MAX_Y))
    return device, bounds


def grabAndDrawInput(device, on_point, on_stroke_end, should_stop=lambda: False):
    """
    Read the same touchpad events and send raw coordinates.
    device: evdev.InputDevice
    on_point: function called when finger moves
    on_stroke_end: function called when finger is lifted
    should_stop: function returns True to stop reading events
    """
    raw_x, raw_y = 0, 0
    touching = False

    device.grab()

    try:
        # Short timeout lets the GUI stop the loop when finger is idle
        while not should_stop():
            ready, _, _ = select.select([device], [], [], 0.1)
            if not ready:
                continue

            for event in device.read():
                # Detect finger down (1) or lifted (0)
                if event.type == ecodes.EV_KEY and event.code == ecodes.BTN_TOUCH:
                    touching = (event.value == 1)
                    if not touching:
                        on_stroke_end()

                # Update raw X and Y coordinates
                elif event.type == ecodes.EV_ABS:
                    if event.code == ecodes.ABS_X:
                        raw_x = event.value
                    elif event.code == ecodes.ABS_Y:
                        raw_y = event.value

                # Raw coordinate pair at the end of the hardware frame
                elif event.type == ecodes.EV_SYN and event.code == ecodes.SYN_REPORT:
                    if touching:
                        on_point(raw_x, raw_y)
    finally:
        device.ungrab()


def main():
    tp, bounds = initTouchpad()
    try:
        grabAndDrawInput(tp, lambda x, y: print(x, y), lambda: print('touch let go'))
    finally:
        tp.close()


if __name__ == '__main__':
    main()
