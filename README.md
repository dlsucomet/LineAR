# LineAR 
LineAR is a augmented reality training system (ARTS) devised for linear transformation 
learning. The current iteration of this system and its features have been tested on a
sizeable amount of learners. 

## Tech Stack
* **Core Language:** Python 3.9+
* **Computer Vision & Matrix Math:** OpenCV (`opencv-python>=4.10.0`), NumPy (`numpy>=2.5.0`)
* **Optical Character Recognition:** PaddlePaddle (`paddlepaddle>=3.0.0`), PaddleOCR (`paddleocr`)
* **Projection Rendering & UI:** Pygame (`pygame>=2.6.1`)
* **Concurrency:** Python `multiprocessing` & `queue` (GIL-bypassing architecture)
* **Hardware Interface:** DirectShow (Windows camera pipeline), overhead webcam, and overhead projector

## Setup 
After installing the dependencies, you must make sure to have a functional and preferably
high quality computer web camera and a projector. Only then should you run `python client/launcher.py` 
and proceed with the system.

Exact measurements for the setup is yet to be included. 
