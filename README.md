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
The experiment setup makes use of a computer web cam and a projector. The projector was placed overhead, 
approximately 31 inches above the surface of the table. The camera is only 17 inches above the table and 
approximately 9.5 inches towards to backside of the projector, as to not block it. A specialized paper 
was also made that was equipped with AruCo markers and quick response (QR) codes to allow for paper
tracking and extracting problems details. 

After installing the dependencies and setting up the hardware, only then should you run `python client/launcher.py`.

