import evdev
from evdev import ecodes
import select

def initKeyboard():
    """
    Returns the Linux keyboard input device.
    """
    # keyboard input device event path
    device = evdev.InputDevice('/dev/input/event3')
    return device


def readKeyboardInput(device, on_toggle, on_sketch_start, on_sketch_end, should_stop=lambda: False):
    """
    Detects Ctrl+M and Ctrl+Shift+B keyboard shortcuts.
    on_toggle: function called when Ctrl+M is pressed.
    on_sketch_start: function called when Ctrl+Shift+B is held.
    on_sketch_end: function called when the sketch shortcut is released.
    should_stop: function returns True to stop reading events.
    """

    pressed_keys = set()
    sketching = False

    ctrl_keys = {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL}
    shift_keys = {ecodes.KEY_LEFTSHIFT, ecodes.KEY_RIGHTSHIFT}

    try:
        while not should_stop():
            ready, _, _ = select.select([device], [], [], 0.1)
            if not ready:
                continue

            for event in device.read():
                if event.type != ecodes.EV_KEY:
                    continue

                # Ignore key repeat events
                if event.value not in (0, 1):
                    continue

                # Track which keys are currently held
                if event.value == 1:
                    pressed_keys.add(event.code)
                else:
                    pressed_keys.discard(event.code)

                ctrl = bool(pressed_keys & ctrl_keys)
                shift = bool(pressed_keys & shift_keys)

                # Ctrl+M: toggle GUI on each M press
                if (event.code == ecodes.KEY_M and event.value == 1 and ctrl and not shift):
                    on_toggle()

                # Ctrl+Shift+B: hold to sketch bool
                combination_held = (ctrl and shift and ecodes.KEY_B in pressed_keys)

                if combination_held and not sketching:
                    sketching = True
                    on_sketch_start()

                elif not combination_held and sketching:
                    sketching = False
                    on_sketch_end()

    finally:
        if sketching:
            on_sketch_end()


def main():
    keyboard = initKeyboard()

    try:
        readKeyboardInput(
            keyboard,
            lambda: print("Toggle GUI"),
            lambda: print("Start sketching"),
            lambda: print("Stop sketching")
        )
    finally:
        keyboard.close()

if __name__ == '__main__':
    main()

