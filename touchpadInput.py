import evdev
from evdev import ecodes

def initTouchpad():
    """
    Returns touchpad object and its bounds
    """
    # Replace X with your touchpad's event number
    device = evdev.InputDevice('/dev/input/event12')
    # Store hardware min/max bounds as variables for your canvas setup
    abs_x = device.absinfo(ecodes.ABS_X)
    abs_y = device.absinfo(ecodes.ABS_Y)

    MIN_X = abs_x.min
    MAX_X = abs_x.max
    MIN_Y = abs_y.min
    MAX_Y = abs_y.max
    
    bounds = ((MIN_X,MAX_X),(MIN_Y,MAX_Y))

    print(f"Canvas Bounds -> X({MIN_X},{MAX_X}) and Y({MIN_Y},{MAX_Y})")
    
    return device, bounds


def grabAndDrawInput(device):

    raw_x, raw_y = 0, 0
    touching = False

    device.grab()

    try:
        for event in device.read_loop():
            # Detect finger down (1) or lifted (0)
            if event.type == ecodes.EV_KEY and event.code == ecodes.BTN_TOUCH:
                touching = (event.value == 1)
                if not touching:
                    # Signal stroke end on canvas
                    print("touch let go")

            # Update raw X and Y coordinates
            elif event.type == ecodes.EV_ABS:
                if event.code == ecodes.ABS_X:
                    raw_x = event.value
                elif event.code == ecodes.ABS_Y:
                    raw_y = event.value

            # Emit raw coordinate pair at the end of the hardware frame
            elif event.type == ecodes.EV_SYN and event.code == ecodes.SYN_REPORT:
                if touching:
                    # Draw to canvas
                    print(raw_x,raw_y)
    finally:
        device.ungrab()

def main():
    tp, bounds = initTouchpad()
    grabAndDrawInput(tp)

main()
