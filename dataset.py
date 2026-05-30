
from roboflow import Roboflow
rf = Roboflow(api_key="Fvjo9ou53Q0dBedWlUVl")
project = rf.workspace("cyphernet").project("fire-and-smoke-detection-orehk-omua1")
version = project.version(1)
dataset = version.download("yolov8")
                