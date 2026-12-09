# Midas Touchpad

Midas Touchpad is a Python application that allows users to sketch math operators and Greek characters on their laptop touchpad, and insert them into the user's selected text field.

The application uses two PyTorch convolutional neural networks (CNNs) trained on the HASYv2 handwritten symbol dataset. It supports 51 mathematical operators and 38 Greek characters. A PyQt6 GUI displays handwritten sketches, converts them into the 32 × 32 grayscale image format accepted by the CNNs, and passes them to the selected classifier. The predicted symbol is then typed using a Linux virtual keyboard through evdev.

## Setup

The application is designed to run on Linux and requires Python, a touchpad, and access to the Linux input devices.

### 1. Clone the repository

```bash
git clone https://github.com/saangelidis/midas-touchpad.git
cd midas-touchpad
```

### 2. Create a virtual environment and install dependencies

```bash
python3 -m venv venv
source venv/bin/activate
python -m pip install -r requirements.txt
```

### 3. Configure input device permissions

If your account does not already have access to the Linux input devices, run:

```bash
sudo usermod -aG input "$USER"
```

The application also requires permission to access `/dev/uinput` for virtual keyboard output.

### 4. Configure keyboard and touchpad devices

Identify the keyboard and touchpad event numbers on your machine by running:

```bash
cat /proc/bus/input/devices
```

Update the device paths in the following files to match your hardware:

- `frontend/keyboardInput.py`
- `frontend/touchpadInput.py`

### 5. Set up the trained classifiers

The following trained classifier files are present in the project root:

- `math-classifier.pkl`
- `greek-classifier.pkl`

If these files were unavailable, they can be created by following the model training instructions below.

## Running the Application

From the project root, run:

```bash
bash midas.sh
```

The shell script creates the venv and launches the application with its window hidden.

## Using Midas Touchpad

1. Press **Ctrl+M** to open the graphical user interface.
2. Select **Math** or **Greek** to choose the appropriate classifier.
3. Hold **Ctrl+Shift+B** while drawing a symbol on the touchpad.
4. Release the keyboard shortcut to return to normal touchpad functionality. Hold the shortcut again to add additional strokes if necessary.
5. Click **Generate** to classify the handwritten symbol.
6. Select the text field where you want the character to appear. Approximately three seconds after prediction, the virtual keyboard will type the corresponding character into the text field.
7. Use **Clear** to erase the current sketch or **Copy to Clipboard** to copy the contents of the application's text area.

Press **Ctrl+M** again to hide the interface.

## Training the Models (Optional)

The HASYv2 dataset is only required for model training. If both trained PKL files are present, the application can run without the dataset.

To train the classifiers, download the HASYv2 dataset from Kaggle into a `data/` directory at the project root, including its `classification-task/` folder. Then, run:

```bash
python classifier.py
```

Each missing classifier is trained and evaluated using the ten folds provided by the HASYv2 dataset. The newly trained model from Fold 10 is saved as its corresponding PKL file.

## Tech Stack

- Python
- PyTorch
- TorchMetrics
- NumPy
- Pandas
- OpenCV
- PyQt6
- evdev
- HASYv2 handwritten symbol dataset
