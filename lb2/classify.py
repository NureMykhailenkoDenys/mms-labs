import sys
from pathlib import Path

from imageai.Prediction import ImagePrediction

ROOT = Path(__file__).resolve().parent
MODELS = ROOT.parent / "tools" / "models"


def main(images):
    prediction = ImagePrediction()
    prediction.setModelTypeAsResNet()
    prediction.setModelPath(str(MODELS / "resnet50_weights_tf_dim_ordering_tf_kernels.h5"))
    prediction.loadModel()
    for path in images:
        names, probabilities = prediction.predictImage(str(path), result_count=5)
        print(f"\n{Path(path).name}")
        for name, prob in zip(names, probabilities):
            print(f"  {name:<24}{float(prob):6.2f} %")


if __name__ == "__main__":
    main(sys.argv[1:] or sorted((ROOT / "input").glob("*.jpg")))
