# Facial Expression Recognition

[Try the live demo on Hugging Face](https://huggingface.co/spaces/MojitoKap/Facial-Expression-Recognition) | [View test results](test_results.txt)

This Gradio app uses a ResNet-18 model fine-tuned in PyTorch to classify facial expressions in portraits. Upload a photo to see predictions for seven labels: **angry**, **disgust**, **fear**, **happy**, **neutral**, **sad**, and **surprise**.

## Run locally

With Python 3 installed, run these commands from the project root:

```bash
python -m pip install -r requirements.txt
python app.py
```

Open the local URL printed in your terminal. The app loads the included `best_finetuned_model.pth` checkpoint, so you can try it without training the model.

## Train and evaluate

Place your images in `data/1/train/` and `data/1/test/`. Inside each folder, create one subfolder per label, such as `data/1/train/happy/`.

Run the commands in order. Training and fine-tuning can overwrite the included checkpoints.

| Step | Command | Model saved | Report |
| --- | --- | --- | --- |
| Train the classifier | `python train.py` | `best_model.pth` | [Training log](training_log.txt) |
| Fine-tune the model | `python finetune.py` | `best_finetuned_model.pth` | [Fine-tuning log](finetuning_log.txt) |
| Evaluate on the test set | `python test.py` | — | [Test results](test_results.txt) |

## Results

The fine-tuned model achieved **60.8% accuracy** on 7,178 test images. The [full report](test_results.txt) includes precision, recall, and F1 scores for each expression, along with a confusion matrix.
