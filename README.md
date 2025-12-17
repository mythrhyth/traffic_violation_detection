### Traffic Signal Violation Detection System using Computer Vision
#### Introduction

The Traffic Signal Violation Detection System is a computer vision–based project designed to automatically detect and classify traffic rule violations from video footage.
The system focuses on three major types of violations frequently observed in traffic monitoring:

1. Red Light Violation Detection

2. No Helmet Detection

3. Three-Person (Triple-Riding) Violation Detection

Using YOLOv3 for object detection and OpenCV for image processing, the system provides accurate and real-time violation alerts through an interactive Tkinter-based GUI. This project helps traffic authorities efficiently monitor traffic, reduce manual supervision, and enhance road safety.

#### Motivation

With the increasing number of vehicles, manual traffic monitoring has become inefficient and error-prone.
This project aims to automate violation detection using computer vision, allowing traffic police to monitor multiple intersections simultaneously and respond to violations promptly and accurately.

#### Objectives

Detect vehicles crossing the signal line during a red light.

Identify motorbike riders not wearing helmets.

Detect instances of three or more people riding on a two-wheeler.

Provide an easy-to-use GUI for monitoring and visualization.

Generate processed video output with all detected violations clearly marked.

#### System Overview

The system processes video footage from traffic cameras and automatically identifies violations in real time.
It consists of two primary components:

Computer Vision Module

Uses YOLOv3 to detect vehicles, persons, and helmets.

Analyzes object positions and relations to determine violations.

Graphical User Interface (GUI)

Allows users to load and process traffic videos.

Displays real-time detection and violation alerts.

Offers options to export processed videos for further review.

#### Methodology
1. Red Light Violation Detection

A virtual stop line is defined within the video frame.

When the traffic signal is red, the system continuously checks the position of detected vehicles relative to this line.

If any vehicle crosses the line during the red phase, it is classified as a red light violation.

The violation is highlighted in the output and logged with frame details.

2. No Helmet Detection

The model identifies persons and helmets in the frame.

For each detected two-wheeler rider, it checks for the presence of a helmet in the head region.

If no helmet is detected, it is flagged as a no helmet violation and recorded in the output.

3. Three-Person (Triple-Riding) Violation Detection

The system counts the number of persons detected in association with each two-wheeler.

If more than two persons are detected, it is marked as a three-person violation.

The violation details are shown in the output video.

#### Implementation
Computer Vision

YOLOv3 is used for fast and accurate object detection.

OpenCV is utilized for video frame processing, bounding box rendering, and tracking.

TensorFlow/Keras serves as the backend for model loading and prediction.

Detection logic combines spatial relationships between detected objects to identify specific violations.

Graphical User Interface (GUI)

Built with Tkinter for user interaction and visualization.

Key functionalities include:

Loading video footage from local storage.

Defining region of interest (signal line) for red light detection.

Starting and stopping detection sessions.

Displaying live frames with detected violations.

Exporting processed videos with violation highlights.

Quick Start Guide

Clone the repository:

git clone https://github.com/yourusername/Traffic-Signal-Violation-Detection-System.git


Update directory paths in:

Project-GUI.py

object_detection.py

Download YOLOv3 weights from the official source:
https://pjreddie.com/media/files/yolov3.weights

Install the required dependencies:

pip install -r requirements.txt


Run the project:

python Project-GUI.py

Libraries and Tools Used

OpenCV – Video and image processing

TensorFlow / Keras – Deep learning model handling

Tkinter – GUI creation

NumPy – Array and matrix operations

Pandas – Data logging and analysis (optional)

Output

The system produces an output video file (output/output.mp4) containing frames with annotated violations.

Each violation (red light, no helmet, or triple riding) is highlighted in real time.

Console logs show detailed timestamps and violation types for each detected event.

Contributing

Contributions are welcome!
Fork this repository, create a new branch, and submit a pull request with a detailed explanation of your improvements.
All contributions will be reviewed before merging.

#### References

Joseph Redmon and Ali Farhadi, “YOLOv3: An Incremental Improvement”

X. Wang et al., “A Video-based Traffic Violation Detection System”, MEC, 2013

G. Ou et al., “Real-Time Vehicular Traffic Violation Detection in Monitoring Streams”, IEEE/WIC/ACM, 2012

How to Perform Object Detection with YOLOv3 in Keras

#### Author

Rhythm Bhetwal
Department of Computer Science and Engineering
Email: [rhythmbhetwal77@gmail.com]
GitHub: github.com/mythrhyth

#### License

This project is licensed under the GNU General Public License v3 (GPLv3).
You are free to use, modify, and distribute the code under the same license terms.
