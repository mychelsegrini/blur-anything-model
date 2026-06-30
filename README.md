# Blur Anything Model 3

![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)
![Python](https://img.shields.io/badge/Python-3.12+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-ee4c2c.svg)

**Author:** Mychel Segrini

**Affiliation:** Williams College and LASIGE, University of Lisbon

This repo contains a slight modification to Meta's SAM3 for blurring objects from images. It can blur humans, license plates, and any kind of item. There is also a script for using EgoBlur, Meta's model specialized on only faces and license plates.

---

## Installation

For this installation, you will need to have `pip` and `python`. Go to your preferred directory and clone this repository. Use your preferred virtual environment. If you use Conda, paste the following for creating and activating a virtual environment:

```bash
conda create --name model-eval python=3.12 &&
conda activate blur
```

Then, for getting the required packages, paste the following:

```bash
pip install torch torchvision &&
pip install git+https://github.com/facebookresearch/detectron2.git@e0ec4e189d438848521aee7926f9900e114229f5 --no-build-isolation
```

### EgoBlur

If you will use EgoBlur, also do:

```bash
pip install -r requirements_egoblur.txt
```

Clone EgoBlur's repo and get the models from its [website](https://www.projectaria.com/tools/egoblur/):

```bash
git clone https://github.com/facebookresearch/EgoBlur
```

Create a `.env` file and configure the following environment variables. Modify them if you are using another model:

```python
ROOT_PATH = "/path/to/root/directory" 
LP_PATH = "models/ego_blur_lp_gen2.jit"
FACE_PATH = "models/ego_blur_face_gen2.jit"
DATA_PATH = "relative/path/to/images"
```

For `ROOT_PATH` and `DATA_PATH`, examples would be:

```python
ROOT_PATH = "/Users/username/lasige" 
DATA_PATH = "dataset"
```

### BAM3

If you will use BAM3, also do:

```bash
pip install -r requirements_bam3.txt
```

For using BAM3, clone the [repo](https://github.com/facebookresearch/sam3.git) follow the instructions from the repo for getting the model in Hugging Face:

```bash
git clone https://github.com/facebookresearch/sam3.git
```

Download `sam3.pt` or `sam3.1_multiplex.pt` from the Hugging Face repo once you get access to it. Create a `.env` file and configure the following environment variables. Modify them if you are using another model:

```python
ROOT_PATH = "/path/to/root/directory" 
BLUR_RELATIVE_PATH = "relative/path/to/folder"
SAM3_RELATIVE_PATH = "relative/path/to/model/directory"
```

For `ROOT_PATH` and `BLUR_RELATIVE_PATH`, examples would be:

```python
ROOT_PATH = "/Users/username/lasige" 
BLUR_RELATIVE_PATH = "blur"
```

Make sure the folder with your images is inside BLUR_RELATIVE_PATH, within a folder called `input`. 

## Usage

You can run for EgoBlur with `python egoblur_blurring.py` and for BAM3 with `python bam3_blurring.py`.

## License
    Copyright [2026] [Mychel Lopes Segrini]

    Licensed under the Apache License, Version 2.0 (the "License");
    you may not use this file except in compliance with the License.
    You may obtain a copy of the License at

        http://www.apache.org/licenses/LICENSE-2.0

    Unless required by applicable law or agreed to in writing, software
    distributed under the License is distributed on an "AS IS" BASIS,
    WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
    See the License for the specific language governing permissions and
    limitations under the License.
