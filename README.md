# Can You Tell an Album's Genre from Its Cover?

This project tests how much an album's cover says about its musical genre. We built our own labeled dataset by web scraping and trained several convolutional networks on it. The answer: **covers carry some information about genre, but the relationship is weak.**

> 📄 **The complete report for this project, which includes methodology, results and analysis, can be found [here (English translation)](report/Report_EN.pdf) or [here (original Spanish version)](report/Informe_ES.pdf).**

*Computer Vision final project, Universidad de San Andrés. By Olivia Browne Corbacho and Felipe Laffaye.*

<img src="report/figs/classes.png" alt="The 16 genres, with an example cover for each" width="420">

## The dataset

At first we found no public dataset that fit, so we built one:

1. **Scraping:** about 6,500 covers and their labels from [Album of the Year](https://www.albumoftheyear.org/).
2. **Relabeling:** the site uses very specific subgenres (354 of them), which we grouped by hand into 16 genres. The mapping is [documented here](https://docs.google.com/document/d/1IcoRHM3r8_oV6LH0khRfKEihelxNIYt52BFO355FL2s/edit?tab=t.0#heading=h.69oh3ulkf4pp) (in Spanish).
3. **Balancing:** alternative rock had more than twice as many albums as the next genre. We dropped the two smallest genres, leaving 14, and compared different ways of balancing the rest.

## Experiments and results

Each experiment was a response to what the previous one showed. A random guess among 14 genres would score about 7%.

| Model | Training data | Test accuracy |
|---|---|---:|
| ResNet50 with self-attention | Up to 500 albums per genre | **16%** |
| EfficientNet-B0 | Up to 500 albums per genre | 15% |
| Small CNN trained from scratch | Up to 500 albums per genre | 11% |
| EfficientNet-B0 | Fully balanced (300 cap, oversampled) | 13% |
| EfficientNet-B0 | Augmented images | **16%** |
| ResNet50† | Augmented images | 14% |
| ResNet50† | Public dataset: 20,000 covers, 20 genres* | 10% |

<sub>*[20k Album Covers within 20 Genres](https://huggingface.co/datasets/eong/20k-Album-Covers-within-20-Genres), found later in the project. With 20 genres, a random guess scores 5%, so this row is not directly comparable to the others.<br>†Trained very briefly: one batch of 32 images per epoch, for 12 and 16 epochs. These results say little about what the model could reach with full training.</sub>

EfficientNet was fine-tuned in full from its ImageNet weights, while ResNet50 kept its pre-trained layers frozen. The typical pattern was overfitting: accuracy climbed on the training covers but stayed flat on new ones.

![EfficientNet accuracy and loss during training](report/figs/efficientnet_training.png)

## Conclusions

- **There is a signal, but it is weak.** The best models did about twice as well as chance, and no approach got much further.
- **Overfitting was not the whole story.** A much smaller network did worse on both training and new data, which points to a weak link between cover and genre rather than just excess model capacity.
- **Balancing and augmentation did not change the outcome** for EfficientNet.
- **Whether more data would help is still open.** The natural next steps are training ResNet50 fully on the 20,000-cover dataset, and building an even larger one.

## Repository structure

| Path | Contents |
|---|---|
| `Data/` | Scraper, genre grouping and balancing scripts, and label files |
| `Images/` | Genre distribution before and after balancing |
| `SimpleCNN-deletedUndersampling/` | Small CNN trained from scratch |
| `EfficientNet-deletedUndersampling/` | EfficientNet-B0, up to 500 albums per genre |
| `EfficientNet-undersamplingOversampling/` | EfficientNet-B0, fully balanced data |
| `EfficientNet-DataAugmentation/` | EfficientNet-B0, augmented images |
| `ResNet-deletedUndersampling1/` | ResNet50 transfer learning scripts |
| `ResNet-DataAugmentation/` | ResNet50, augmented images |
| `ResNet-HF-Dataset/` | ResNet50, public 20-genre dataset |
| `report/` | Full report (English and Spanish) and its LaTeX source |

Most model folders also include trained weights (`.pth`).

## Running it

The notebooks were written for Google Colab with a GPU, and their saved outputs can be read directly on GitHub. The main dependencies are PyTorch, torchvision, scikit-learn, pandas, matplotlib and seaborn.

- **`ResNet-HF-Dataset/`** is the easiest to rerun, since it loads its data from Hugging Face.
- **The other notebooks** download our dataset from Roboflow, which requires access to the project's workspace and your own API key in place of `YOUR_ROBOFLOW_API_KEY`. The cover images are not included in this repository.
- **The Python scripts** contain absolute paths that need to be changed to your own.
