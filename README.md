\## Datasets Used



BreedVision utilizes separate animal breed classification models based on the EfficientNet-B0 architecture. Each model specializes in a particular animal category.



\### 1. Cattle and Buffalo Classification



The bovine classification module uses an existing trained EfficientNet-B0 checkpoint with a dual-head classification architecture.



\- \*\*Breed classes:\*\* 48

\- \*\*Species classes:\*\* Cattle, Buffalo and Other

\- \*\*Input resolution:\*\* 224 × 224 pixels

\- \*\*Model checkpoint:\*\* `breedvision\_model\_recovered.pth`

\- \*\*Class mapping:\*\* `classes.py`

\- \*\*Original dataset source:\*\* Not currently available for verification.



The original trained model was recovered and integrated into BreedVision without retraining.



\### 2. Stanford Dogs Dataset



The Stanford Dogs Dataset is a fine-grained image classification dataset developed using images and annotations from ImageNet. It contains dog breeds from around the world with variations in appearance, pose, lighting and background.



\- \*\*Total images:\*\* 20,580

\- \*\*Number of breeds:\*\* 120

\- \*\*Input resolution:\*\* 224 × 224 pixels

\- \*\*Task:\*\* Multi-class breed classification

\- \*\*Model:\*\* EfficientNet-B0

\- \*\*Test accuracy:\*\* 80.94%

\- \*\*Model checkpoint:\*\* `models/dog\_breed\_best.pth`



\*\*Dataset Links:\*\*



\- \[Hugging Face — Stanford Dogs Dataset](https://huggingface.co/datasets/RMASD/stanford-dogs)

\- \[Stanford Dogs — Original Dataset Website](http://vision.stanford.edu/aditya86/ImageNetDogs/)



\### 3. Oxford-IIIT Pet Dataset



The Oxford-IIIT Pet Dataset was developed by researchers from the University of Oxford and IIIT Hyderabad. It contains 7,349 images across 37 pet breeds, including 12 cat breeds and 25 dog breeds.



BreedVision uses only the cat subset of this dataset for cat breed classification.



\- \*\*Cat images:\*\* Approximately 2,400

\- \*\*Number of cat breeds:\*\* 12

\- \*\*Training split:\*\* 70%

\- \*\*Validation split:\*\* 15%

\- \*\*Testing split:\*\* 15%

\- \*\*Input resolution:\*\* 224 × 224 pixels

\- \*\*Model:\*\* EfficientNet-B0

\- \*\*Test accuracy:\*\* 92.50%

\- \*\*Model checkpoint:\*\* `models/cat\_breed\_best.pth`



\*\*Supported Cat Breeds:\*\*



Abyssinian, Bengal, Birman, Bombay, British Shorthair, Egyptian Mau, Maine Coon, Persian, Ragdoll, Russian Blue, Siamese and Sphynx.



\*\*Dataset Links:\*\*



\- \[Official Oxford-IIIT Pet Dataset](https://www.robots.ox.ac.uk/\~vgg/data/pets/)

\- \[Hugging Face — Oxford-IIIT Pet Dataset](https://huggingface.co/datasets/timm/oxford-iiit-pet)



\### Dataset Summary



| Animal | Breed Classes | Images | Test Accuracy |

|---|---:|---:|---:|

| Cattle/Buffalo module | 48 | Not verified | Not evaluated |

| Dog | 120 | 20,580 | 80.94% |

| Cat | 12 | \~2,400 | 92.50% |

| Total | 180 | — | — |



\### Dataset Availability



The original dataset folders are intentionally excluded from this GitHub repository to reduce repository size and avoid unnecessary redistribution of training images.



Users can download the publicly available datasets from their respective sources for training and experimentation.



The trained model checkpoints and class mapping files are included in the repository, allowing users to run the application without downloading the training datasets.



Users should comply with the respective dataset licenses and attribution requirements.

