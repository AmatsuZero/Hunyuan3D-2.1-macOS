# Hunyuan 3D is licensed under the TENCENT HUNYUAN NON-COMMERCIAL LICENSE AGREEMENT
# except for the third-party components listed below.
# Hunyuan 3D does not impose any additional limitations beyond what is outlined
# in the repsective licenses of these third-party components.
# Users must comply with all terms and conditions of original licenses of these third-party
# components and must ensure that the usage of the third party components adheres to
# all relevant laws and regulations.

# For avoidance of doubts, Hunyuan 3D means the large language models and
# their software and algorithms, including trained model weights, parameters (including
# optimizer states), machine-learning model code, inference-enabling code, training-enabling code,
# fine-tuning enabling code and other elements of the foregoing made publicly available
# by Tencent in accordance with TENCENT HUNYUAN COMMUNITY LICENSE AGREEMENT.

from threading import Lock

from PIL import Image


class BackgroundRemover:
    def __init__(self):
        self.session = None
        self._init_lock = Lock()

    def __call__(self, image: Image.Image):
        if image.mode == "RGBA":
            if image.getchannel("A").getextrema()[0] < 255:
                return image
            image = image.convert("RGB")

        with self._init_lock:
            if self.session is None:
                from rembg import new_session

                self.session = new_session()

        from rembg import remove

        return remove(image, session=self.session, bgcolor=[255, 255, 255, 0])
