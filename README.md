# Deep learning in python

# Image Classification with ConvNets

## 1. Introduction to ConvNets (MNIST)

We'll start by building a basic Convolutional Neural Network (ConvNet) to classify MNIST images.

```python
import keras
from keras import layers

inputs = keras.Input(shape=(28, 28, 1))
x = layers.Conv2D(filters=64, kernel_size=3, activation="relu")(inputs)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=128, kernel_size=3, activation="relu")(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(10, activation="softmax")(x)

model = keras.Model(inputs=inputs, outputs=outputs)
```

> **Note:** A ConvNet takes input tensors of shape `(image_height, image_width, image_channels)`, not including the batch dimension. Here, we configure the ConvNet to process inputs of size `(28, 28, 1)`—the format of MNIST images.
> 

### Model Architecture

Let's display the architecture of our ConvNet.

```python
model.summary()
```

The output of every `Conv2D` and `MaxPooling2D` layer is a 3D tensor of shape `(height, width, channels)`. The width and height dimensions shrink as you go deeper in the model. The number of channels is controlled by the first argument passed to the `Conv2D` layers (64, 128, or 256).

### Training on MNIST

```python
from keras.datasets import mnist

# Load data
(train_images, train_labels), (test_images, test_labels) = mnist.load_data()

# Preprocess training data
train_images = train_images.reshape((60000, 28, 28, 1))
train_images = train_images.astype("float32") / 255

# Apply the same preprocessing to test images
test_images = test_images.reshape((10000, 28, 28, 1))
test_images = test_images.astype("float32") / 255

# Compile and train
model.compile(
    optimizer="adam", 
    loss="sparse_categorical_crossentropy", 
    metrics=["accuracy"]
)
```

<aside>
💡

**Key Concepts in ConvNets**

- **Translation Invariance**: The patterns they learn are translation invariant, which is a powerful inductive bias.
- **Stride**: Determines how the filter moves across the input.
- **Padding**: Adjusts the output size by adding extra pixels around the input.
</aside>

---

## 2. Training an Image Model from Scratch

### (Dogs vs. Cats Dataset)

First, we prepare the dataset by creating subsets for training, validation, and testing.

```python
import os, shutil, pathlib

# Define source and destination directories
original_dir = pathlib.Path("train")
new_base_dir = pathlib.Path("dogs_vs_cats_small")

def make_subset(subset_name, start_index, end_index):
    """Create a subset of images for cats and dogs."""
    for category in ("cat", "dog"):
        dir = new_base_dir / subset_name / category
        os.makedirs(dir, exist_ok=True)
        fnames = [f"{category}.{i}.jpg" for i in range(start_index, end_index)]
        for fname in fnames:
            shutil.copyfile(src=original_dir / fname, dst=dir / fname)

# Create train, validation, and test subsets
make_subset("train", start_index=0, end_index=1000)
make_subset("validation", start_index=1000, end_index=1500)
make_subset("test", start_index=1500, end_index=2500)
```

We now have 2,000 training images, 1,000 validation images, and 2,000 test images. Each split contains an equal number of samples from each class. This is a balanced binary classification problem.

### Building the Model

```python
import keras
from keras import layers

inputs = keras.Input(shape=(180, 180, 3))
# Rescale inputs to [0, 1] range
x = layers.Rescaling(1.0/255)(inputs)

x = layers.Conv2D(filters=32, kernel_size=3, activation="relu")(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=64, kernel_size=3, activation="relu")(x)
x = layers.MaxPooling2D(pool_size=2)(x)
x = layers.Conv2D(filters=128, kernel_size=3, activation="relu")(x)
x = layers.GlobalAveragePooling2D()(x)
outputs = layers.Dense(1, activation="sigmoid")(x)

model = keras.Model(inputs=inputs, outputs=outputs)

model.compile(
    optimizer="adam", 
    loss="binary_crossentropy", 
    metrics=["accuracy"]
)
```

### Data Loading

```python
from keras.utils import image_dataset_from_directory

# Define batch size and image dimensions
batch_size = 32
image_size = (180, 180)

# Load datasets
train_dataset = image_dataset_from_directory(
    new_base_dir / "train", 
    image_size=image_size, 
    batch_size=batch_size
)
validation_dataset = image_dataset_from_directory(
    new_base_dir / "validation", 
    image_size=image_size, 
    batch_size=batch_size
)
test_dataset = image_dataset_from_directory(
    new_base_dir / "test", 
    image_size=image_size, 
    batch_size=batch_size
)

# Training with callbacks
callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath="convnet_from_scratch.keras",
        save_best_only=True,
        monitor="val_loss",
    )
]

history = [model.fit](http://model.fit)(
    train_dataset,
    epochs=50,
    validation_data=validation_dataset,
    callbacks=callbacks,
)

---
## 3. Data Augmentation
```

To reduce overfitting, we can use data augmentation.

```python
data_augmentation_layers = [
    layers.RandomFlip("horizontal"),
    layers.RandomRotation(0.1),
    layers.RandomZoom(0.2)
]

def data_augmentation(images):
    for layer in data_augmentation_layers:
        images = layer(images)
    return images, targets

# Apply to dataset
augmented_train_dataset = train_[dataset.map](http://dataset.map)(
    lambda x, y: (data_augmentation(x), y),
    num_parallel_calls=8
)
```

---

## 4. Transfer Learning (Using a Pretrained Model)

We can use `keras_hub` (or `keras.applications`) to load a pretrained model like Xception.

```python
import keras_hub

# Load the base model
conv_base = keras_hub.models.Backbone.from_preset("xception_41_imagenet")
```

### Feature Extraction (Fast, No Augmentation)

We extract features using the base model and train a small classifier on top.

```python
preprocessor = keras_hub.layers.ImageConverter.from_preset(
    "xception_41_imagenet",
    image_size=(180, 180),
)

def get_features_and_labels(dataset):
    all_features = []
    all_labels = []
    for images, labels in dataset:
        preprocessed_images = preprocessor(images)
        features = conv_base.predict(preprocessed_images, verbose=0)
        all_features.append(features)
        all_labels.append(labels)
    return np.concatenate(all_features), np.concatenate(all_labels)

train_features, train_labels = get_features_and_labels(train_dataset)
val_features, val_labels = get_features_and_labels(validation_dataset)
test_features, test_labels = get_features_and_labels(test_dataset)

# Define and train the classifier
inputs = keras.Input(shape=(6, 6, 2048)) # Output shape of Xception base
x = layers.GlobalAveragePooling2D()(inputs)
x = layers.Dense(256, activation="relu")(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(inputs, outputs)

model.compile(loss="binary_crossentropy", optimizer="adam", metrics=["accuracy"])

history = [model.fit](http://model.fit)(
    train_features,
    train_labels,
    epochs=10,
    validation_data=(val_features, val_labels),
    callbacks=callbacks,
)

> **Result:** Validation accuracy reaches \~98%. However, overfitting may occur quickly because we aren't using data augmentation.
```

### Feature Extraction with Augmentation (Freezing)

This method is slower but allows data augmentation. We freeze the convolutional base and train the whole pipeline.

```python
# Freeze the base
conv_base.trainable = False

# Check trainable weights
print(f"Trainable weights after freezing: {len(conv_base.trainable_weights)}")
```

Freezing prevents the weights of the pretrained base from being updated during the initial training of the new top layers, preserving the learned features.

```python
inputs = keras.Input(shape=(180, 180, 3))
x = preprocessor(inputs)
x = conv_base(x)
x = layers.GlobalAveragePooling2D()(x)
x = layers.Dense(256)(x)
x = layers.Dropout(0.25)(x)
outputs = layers.Dense(1, activation="sigmoid")(x)
model = keras.Model(inputs, outputs)

model.compile(
    loss="binary_crossentropy",
    optimizer="adam",
    metrics=["accuracy"]
)

callbacks = [
    keras.callbacks.ModelCheckpoint(
        filepath="feature_extraction_with_data_augmentation.keras",
        save_best_only=True,
        monitor="val_loss"
    )
]

history = model.fit(
    augmented_train_dataset,
    epochs=30,
    validation_data=validation_dataset,
    callbacks=callbacks
)

test_model = keras.models.load_model(
    "feature_extraction_with_data_augmentation.keras"
)
test_loss, test_acc = test_model.evaluate(test_dataset)
```

## 5. Image Segmentation

Image segmentation is the task of classifying each pixel in an image. There are three main types:

- **Semantic segmentation**: Each pixel is independently classified into a semantic category.
- **Instance segmentation**: Seeks to parse out individual object instances.
- **Panoptic segmentation**: Combines semantic and instance segmentation by assigning to each pixel both a semantic label and an instance label.

### Training a Segmentation Model from Scratch

First, we load the image and annotation paths:

```python
import pathlib

input_dir = pathlib.Path("images")
target_dir = pathlib.Path("annotations/trimaps")

input_img_paths = sorted(input_dir.glob("*.jpg"))
target_paths = sorted(target_dir.glob("[!.]*.png"))
```

We can visualize the images and their corresponding segmentation masks:

```python
import matplotlib.pyplot as plt
from keras.utils import load_img, img_to_array, array_to_img

plt.axis("off")
plt.imshow(load_img(input_img_paths[9]))
```

To display the segmentation target (mask), we normalize the pixel values:

```python
def display_target(target_array):
    # The original labels are 1, 2, and 3. We subtract 1 so that the labels 
    # range from 0 to 2, then multiply by 127 so that the labels become 
    # 0 (black), 127 (gray), 254 (near-white).
    normalized_array = (target_array.astype("uint8") - 1) * 127
    plt.axis("off")
    plt.imshow(normalized_array[:, :, 0])

# Load the mask as grayscale so it has a single color channel
img = img_to_array(load_img(target_paths[9], color_mode="grayscale"))
display_target(img)
```

```python
import numpy as np
import random

# Define image dimensions and count
img_size = (200, 200)
num_imgs = len(input_img_paths)

def path_to_input_image(path):
    """Load and preprocess an input image."""
    return img_to_array(load_img(path, target_size=img_size))

def path_to_target(path):
    """Load and preprocess a target segmentation mask."""
    img = img_to_array(
        load_img(path, target_size=img_size, color_mode="grayscale")
    )
    # Convert labels from 1-3 to 0-2
    img = img.astype("uint8") - 1
    return img

# Preallocate arrays for images and targets
input_imgs = np.zeros((num_imgs,) + img_size + (3,), dtype="float32")
targets = np.zeros((num_imgs,) + img_size + (1,), dtype="uint8")

# Load all images and targets
for i in range(num_imgs):
    input_imgs[i] = path_to_input_image(input_img_paths[i])
    targets[i] = path_to_target(target_paths[i])

print(f"Loaded {num_imgs} images and their corresponding segmentation masks.")
```

**Note 1:** We resize all images to 200 × 200 for this example.

**Note 2:** This represents the total number of samples in the dataset.

**Note 3:** We shuffle the file paths (originally sorted by breed). Using the same seed (1337) for both operations ensures that input paths and target paths remain aligned.

**Note 4:** We subtract 1 to convert labels from 1–3 to 0–2.

**Note 5:** We load all images into the `input_imgs` float32 array and their masks into the `targets` uint8 array in the same order. Input images have three channels (RGB values), while target masks have a single channel containing integer labels.

num_val_samples = 1000

train_input_imgs = input_imgs[:-num_val_samples]

train_targets = targets[:-num_val_samples]

val_input_imgs = input_imgs[-num_val_samples:]

val_targets = targets[-num_val_samples:]

**#1 Reserve 1,000 samples for validation**

**#2 Split the data into training and validation sets**

### Building and Training the Segmentation Model

Import the necessary layers:

```python
import keras 
from keras.layers import Rescaling, Conv2D, Conv2DTranspose
```

Define the model architecture:

```python
def get_model(img_size, num_classes):
    inputs = keras.Input(shape=img_size + (3,))
    x = Rescaling(1.0 / 255)(inputs)

    x = Conv2D(64, 3, strides=2, activation="relu", padding="same")(x)
    x = Conv2D(64, 3, activation="relu", padding="same")(x)
    x = Conv2D(128, 3, strides=2, activation="relu", padding="same")(x)
    x = Conv2D(128, 3, activation="relu", padding="same")(x)
    x = Conv2D(256, 3, strides=2, padding="same", activation="relu")(x)
    x = Conv2D(256, 3, activation="relu", padding="same")(x)

    x = Conv2DTranspose(256, 3, activation="relu", padding="same")(x)
    x = Conv2DTranspose(256, 3, strides=2, activation="relu", padding="same")(x)
    x = Conv2DTranspose(128, 3, activation="relu", padding="same")(x)
    x = Conv2DTranspose(128, 3, strides=2, activation="relu", padding="same")(x)
    x = Conv2DTranspose(64, 3, activation="relu", padding="same")(x)
    x = Conv2DTranspose(64, 3, strides=2, activation="relu", padding="same")(x)
    
    outputs= Conv2D(num_classes, 3, activation="softmax" , padding="same")(x)
    
    return keras.Models(inputs, outputs)
    
    
    model= get_model(img_size=img_size, num_classes=3)
```

**#1 Rescale input images to the [0–1] range.**

**#2 Use padding="same" throughout to prevent border effects on feature map dimensions.**

**#3 Apply a per-pixel three-way softmax at the output to classify each pixel into one of three categories.**

### Understanding the Model Architecture

**Encoder (Downsampling)**

The first half of the model compresses the input image using a stack of `Conv2D` layers with increasing filter sizes. We downsample three times by a factor of two, producing feature maps of size `(25, 25, 256)`. Each spatial location in these compressed feature maps encodes information about a large region of the original image.

**Why Use Strided Convolutions?**

Unlike classification models that use `MaxPooling2D`, we downsample using strided convolutions. This is crucial for segmentation because max pooling discards precise spatial information—it returns one value per 2×2 window without tracking which of the four positions it came from. Strided convolutions preserve location information while downsampling, which is essential for producing accurate per-pixel masks.

**Decoder (Upsampling)**

The second half uses `Conv2DTranspose` layers to reverse the downsampling process. Starting from `(25, 25, 256)` feature maps, we progressively upsample back to the original dimensions `(200, 200, 3)`. `Conv2DTranspose` is a learnable upsampling operation: for example, `Conv2D(128, 3, strides=2)` transforms `(100, 100, 64)` to `(50, 50, 128)`, and `Conv2DTranspose(64, 3, strides=2)` reverses it back to `(100, 100, 64)`.

```python
foreground_iou = keras.metrics.IoU(
    num_classes=3,
    target_class_ids=(0,),
    name="foreground_iou",
    sparse_y_true=True,
    sparse_y_pred=False,
)
```

**#1 Total number of classes in the segmentation task**

**#2 We're interested in IoU for the foreground class (class 0)**

**#3 True labels are sparse integers**

**#4 Predictions are one-hot encoded (from softmax)**

```python
model.compile(
    optimizer="adam",
    loss="sparse_categorical_crossentropy",
    metrics=[foreground_iou]
)

callbacks = [
    keras.callbacks.ModelCheckpoint("oxford_segmentation.keras")
]

history = model.fit(
    train_input_imgs,
    train_targets,
    epochs=50,
    callbacks=callbacks,
    batch_size=64,
    validation_data=(val_input_imgs, val_targets),
)
```

Visualize the training progress:

```python
epochs = range(1, len(history.history["loss"]) + 1)
loss = history.history["loss"]
val_loss = history.history["val_loss"]

plt.figure()
plt.plot(epochs, loss, "r--", label="Training loss")
plt.plot(epochs, val_loss, "b", label="Validation loss")
plt.title("Training and validation loss")
plt.legend()
```

Using a Pretrained Segmentation Model

```python
import keras_hub

model = keras_hub.models.ImageSegmenter.from_preset("sam_huge_salb")

path = keras.utils.get_file(
    origin="https://s3.amazonaws.com/keras.io/img/book/fruits.jpg"
)

pil_image = keras.utils.load_img(path)
image_array = keras.utils.img_to_array(pil_image)
```

```python
from keras import ops

image_size = (1024, 1024)

def resize_and_pad(x):
    return ops.image.resize(x, image_size)

image = resize_and_pad(image_array)
```

```python
import matplotlib.pyplot as plt
from keras import ops

def show_image(image, ax):
    """Display an image on the given axis."""
    ax.imshow(ops.convert_to_numpy(image).astype("uint8"))

def show_mask(mask, ax):
    """Overlay a segmentation mask with transparency."""
    color = np.array([30 / 255, 144 / 255, 255 / 255, 0.6])
    h, w, _ = mask.shape
    mask_image = mask.reshape(h, w, 1) * color.reshape(1, 1, -1)
    ax.imshow(mask_image)

def show_points(points, ax):
    """Display prompt points as green stars."""
    x, y = points[:, 0], points[:, 1]
    ax.scatter(x, y, c="green", marker="*", s=375, ec="white", lw=1.25)

def show_box(box, ax):
    """Draw a bounding box in red."""
    box = box.reshape(-1)
    x0, y0 = box[0], box[1]
    w, h = box[2] - box[0], box[3] - box[1]
    ax.add_patch(plt.Rectangle((x0, y0), w, h, ec="red", fc="none", lw=2))
```

## Text Classification

### Introduction to Tokenization

Consider the following example text:

```python
text = "the quick brown fox jumped over the lazy dog"
```

To process this text, we need to tokenize it. First, let's import the regex library:

```python
import regex as re
```

We can define a simple character splitting function:

```python
def split_chars(text):
    return re.findall(r".", text)
```

### Basic Steps for Tokenization

1. Standardization
2. Splitting
3. Indexing

### Building a Character Tokenizer

Here's a complete implementation of a character tokenizer class:

```python
class CharTokenizer:
    def __init__(self, vocabulary):
        self.vocabulary = vocabulary
        self.unk_id = vocabulary["[UNK]"]
    
    def standardize(self, inputs):
        return inputs.lower()
    
    def split(self, inputs):
        return re.findall(r".", inputs)
    
    def index(self, tokens):
        return [self.vocabulary.get(t, self.unk_id) for t in tokens]
    
    def __call__(self, inputs):
        inputs = self.standardize(inputs)
        tokens = self.split(inputs)
        indices = self.index(tokens)
        return indices
```

### Loading Training Data

We'll use the Moby Dick text as our training corpus:

```python
import keras

filename = keras.utils.get_file(
    origin="https://www.gutenberg.org/files/2701/old/moby10b.txt",
)
moby_dick = list(open(filename, "r"))

vocabulary = compute_char_vocab(moby_dick, max_size=100)
char_tokenizer = CharTokenizer(vocabulary)
```

### Building a Word-Level Vocabulary

For word-level tokenization, we need to compute a vocabulary from our corpus:

```python
def compute_word_vocab(inputs, max_size):
    word_counts = collections.Counter()
    for x in inputs:
        x = x.lower()
        tokens = re.findall(r"[\w]+|[.,!?:]", x)
        word_counts.update(tokens)
    
    vocabulary = ["[UNK]"]
    most_common = word_counts.most_common(max_size - len(vocabulary))
    for token, count in most_common:
        vocabulary.append(token)
    return dict((token, i) for i, token in enumerate(vocabulary))
```

what is Byte pair encoding algo explain in detail

**Byte Pair Encoding (BPE)** is a subword tokenization algorithm that iteratively merges the most frequent pairs of characters or character sequences in a corpus. It strikes a balance between character-level and word-level tokenization.

**How BPE Works:**

1. **Start with characters**: Begin with a vocabulary of individual characters from your text.
2. **Count pairs**: Count the frequency of all adjacent character pairs in the corpus.
3. **Merge most frequent pair**: Find the most common pair and merge it into a single token, adding it to the vocabulary.
4. **Repeat**: Continue this process for a predetermined number of iterations or until reaching a target vocabulary size.

**Detailed Example:**

Let's say we have this simple corpus:

```python
corpus = [
    "low low low low low",
    "lower lower lower",
    "newest newest newest newest newest newest",
    "widest widest widest"
]
```

**Step 1: Initial representation (character level)**

```python
l o w _    (5 times)
l o w e r _    (3 times)
n e w e s t _    (6 times)
w i d e s t _    (3 times)
```

Note: "_" represents a word boundary/space.

**Step 2: Count all adjacent pairs**

```python
Most frequent pairs:
("e", "s"): 9 times  (6 from "newest" + 3 from "widest")
("s", "t"): 9 times
("e", "w"): 6 times
("n", "e"): 6 times
("l", "o"): 8 times  (5 from "low" + 3 from "lower")
```

**Step 3: Merge most frequent pair**

Let's merge ("e", "s") → "es":

```python
l o w _
l o w e r _
n e w es t _
w i d es t _

Vocabulary: [l, o, w, e, r, n, s, t, i, d, _, es]
```

**Step 4: Continue merging**

Next merge ("es", "t") → "est":

```python
l o w _
l o w e r _
n e w est _
w i d est _

Vocabulary: [l, o, w, e, r, n, s, t, i, d, _, es, est]
```

Then merge ("l", "o") → "lo":

```python
lo w _
lo w e r _
n e w est _
w i d est _

Vocabulary: [l, o, w, e, r, n, s, t, i, d, _, es, est, lo]
```

Continue until reaching desired vocabulary size...

**Key Benefits:**

- **Handles unknown words**: Any word can be broken into subword units, even if it wasn't in the training data
- **Compact vocabulary**: More efficient than word-level (smaller vocab) but more semantic than character-level
- **Captures morphology**: Common prefixes/suffixes like "un-", "-ing", "-est" become tokens

**Real-world usage:**

BPE is used in major models like GPT, where the vocabulary typically contains 50,000+ tokens including common words ("the", "and"), subwords ("ing", "est"), and individual characters as fallbacks.

```
from keras.utils import text_dataset_from_directory

batch_size = 32
train_ds = text_dataset_from_directory(train_dir, batch_size=batch_size)
val_ds = text_dataset_from_directory(val_dir, batch_size=batch_size)
test_ds = text_dataset_from_directory(test_dir, batch_size=batch_size)
```

### Using Data with PyTorch

### Loading a Dataset

First, import the datasets module from torchvision:

```python
from torchvision import datasets
```

Load the FashionMNIST dataset:

```python
train_dataset = datasets.FashionMNIST(
    root='./data', 
    train=True, 
    download=True, 
    transform=transform()
)
```

### Splitting the Dataset

Import the random_split function:

```python
from torch.utils.data import random_split
```

Calculate split sizes (70% train, 15% validation, 15% test):

```python
total_count = len(dataset)
train_count = int(0.7 * total_count)
val_count = int(0.15 * total_count)
test_count = total_count - train_count - val_count

train_dataset, val_dataset, test_dataset = random_split(
    dataset, 
    [train_count, val_count, test_count]
)
```

### Defining Transforms

Create a composition of transforms for data augmentation:

```python
train_transform = transforms.Compose([
    transforms.Resize((150, 150)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomRotation(20),
    transforms.RandomAffine(
        degrees=0,  # No rotation
        translate=(0.2, 0.2),  # Translate up to 20% x and y
        scale=(0.8, 1.2),  # Zoom in or out by 20%
        shear=20,  # Shear by up to 20 degrees
    ),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
])
```

### Loading Data from Directories

Load training and validation datasets from their respective directories:

```python
train_dataset = datasets.ImageFolder(
    root=training_dir, 
    transform=train_transform
)
val_dataset = datasets.ImageFolder(
    root=validation_dir, 
    transform=train_transform
)
```

### Creating Data Loaders

Create DataLoader instances for batching:

```python
train_loader = DataLoader(train_dataset, batch_size=32)
val_loader = DataLoader(val_dataset, batch_size=32)
```

### Understanding Device Placement and Pipelining

### The .to(device) Pattern

When working with PyTorch, you'll notice the `.to(device)` methodology. For training or inference, you'll use `.to("cuda")` to move data or models to the GPU. However, for data extraction and transformation, we don't use this because it would waste GPU resources.

### The Problem: Idle Time

When working with large datasets that require batch preparation, you encounter significant idle time. While the first batch is being prepared on the CPU, the GPU/TPU sits idle. Then, when that batch is ready and sent to the GPU/TPU for training, the CPU becomes idle until training completes and it can start preparing the second batch.

<aside>
This sequential approach creates inefficiency, with both CPU and GPU/TPU experiencing periods of inactivity.

</aside>

### The Solution: Pipelining

The optimal approach is to work in parallel—preparing and training simultaneously. This process is called ***pipelining***.

**How pipelining works:**

1. While the CPU prepares the first batch, the GPU/TPU is initially idle
2. Once the first batch is ready, the GPU/TPU begins training
3. In parallel, the CPU prepares the second batch
4. This pattern continues, minimizing idle time on both devices

### Optimizing with Batch Size

The time to train batch *n* – 1 and prepare batch *n* won't always align perfectly:

- If training is shorter, the GPU/TPU will have idle periods
- If training is longer, the CPU will have idle periods

Choosing the correct batch size helps optimize this balance. Since GPU/TPU time is typically more expensive, you'll want to minimize its idle time.

<aside>
**Key Insight:** This is why we use batching even for simple datasets like MNIST—the pipelining model ensures a consistent ETL pattern regardless of dataset size.

</aside>

The optimal approach is to work in parallel—preparing and training simultaneously. This process is called ***pipelining***.

### Parallelizing ETL to Improve Training Performance

**Import Required Libraries**

```python
from torchvision.transforms import transforms
from torchvision.datasets import CIFAR10
from torch.utils.data import DataLoader
import torch
```

**Define Data Transforms**

Create a composition of transforms to normalize the CIFAR10 dataset:

```python
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])
```

**Load the Dataset**

```python
dataset = CIFAR10(
    root='./data',
    train=True,
    download=True,
    transform=transform
)
```

**Create Data Loader with Parallel Workers**

The `num_workers=4` parameter enables parallel data loading, which is key to pipelining:

```python
train_loader = DataLoader(
    dataset,
    batch_size=64,
    shuffle=True,
    num_workers=4
)
```

<aside>
**Key Point:** The `num_workers` parameter enables parallel processing, allowing the CPU to prepare multiple batches simultaneously while the GPU trains on the current batch.

</aside>

**Define the Model**

```python
model = torch.nn.Sequential(
    torch.nn.Linear(3*32*32, 500),
    torch.nn.ReLU(),
    torch.nn.Linear(500, 10)
)
```

**Configure Optimizer and Loss Function**

```python
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.CrossEntropyLoss()
```

**Training Loop**

Define a training function that processes batches:

```python
def train(model, data_loader):
    model.train()
    for batch_idx, (inputs, targets) in enumerate(data_loader):
        # Flatten the input images
        inputs = inputs.view(inputs.size(0), -1)
        
        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        
        # Backward pass and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        
        # Print progress every 100 batches
        if batch_idx % 100 == 0:
            print(f"Train Epoch: {batch_idx} Loss: {loss.item():.4f}")

# Run training
train(model, train_loader)
```

<aside>
**Performance Tip:** With `num_workers=4`, four CPU processes work in parallel to prepare batches. While the GPU trains on batch *n*, the CPU workers are already preparing batches *n+1*, *n+2*, *n+3*, and *n+4*, minimizing GPU idle time.

</aside>

show how regex works give me an example

**Regular Expressions (Regex) Overview**

Regular expressions are patterns used to match character combinations in strings. They're powerful tools for searching, validating, and manipulating text.

**Basic Regex Syntax:**

- `.` - Matches any single character except newline
- `*` - Matches 0 or more of the preceding character
- `+` - Matches 1 or more of the preceding character
- `?` - Matches 0 or 1 of the preceding character
- `[]` - Character class (matches any character inside)
- `^` - Start of string
- `$` - End of string
- `\d` - Matches any digit (0-9)
- `\w` - Matches any word character (letters, digits, underscore)
- `\s` - Matches any whitespace character

**Python Examples:**

```python
import re

# Example 1: Finding email addresses
text = "Contact us at support@example.com or sales@company.org"
emails = re.findall(r'\w+@\w+\.\w+', text)
print(emails)  # ['support@example.com', 'sales@company.org']

# Example 2: Validating phone numbers
phone = "123-456-7890"
pattern = r'^\d{3}-\d{3}-\d{4}$'
if re.match(pattern, phone):
    print("Valid phone number")

# Example 3: Extracting dates
text = "Meeting on 2025-12-23 and 2026-01-15"
dates = re.findall(r'\d{4}-\d{2}-\d{2}', text)
print(dates)  # ['2025-12-23', '2026-01-15']

# Example 4: Replacing text
text = "Hello world! Hello everyone!"
new_text = re.sub(r'Hello', 'Hi', text)
print(new_text)  # 'Hi world! Hi everyone!'

# Example 5: Splitting strings
text = "apple,banana;orange:grape"
fruits = re.split(r'[,;:]', text)
print(fruits)  # ['apple', 'banana', 'orange', 'grape']
```

**Common Use Cases:**

- Email and phone number validation
- Data extraction from logs or documents
- Text cleaning and preprocessing
- Search and replace operations
- URL parsing
- Password validation

## Understanding Tensors

A tensor is a multi-dimensional array that can have any number of dimensions. Tensors are the fundamental data structure in deep learning, representing everything from scalars (0D) to vectors (1D), matrices (2D), and higher-dimensional data.

### Image Tensors

Images are represented as tensors with different shapes depending on whether they're grayscale or color:

- **Grayscale Images**: Represented as a 2D tensor with shape `(height, width)`, where each element stores the pixel intensity value (typically 0-255).
- **Color Images**: Represented as a 3D tensor with shape `(height, width, 3)`, where the last dimension contains the three RGB color channels.

## Working with Image Data

Images are stored in compressed formats like JPEG or PNG, which balance visual quality with file size efficiency. Each pixel in an image contains intensity values for one or more color channels:

- **24-bit Color Images**: Use 8 bits per channel for red, green, and blue, allowing 256 intensity levels (0-255) per channel.
- **32-bit Color Images**: Include an additional 8-bit alpha channel for transparency control.

### Example: Understanding Pixel Values

Consider a bright green pixel:

- Red channel: 0 (no red)
- Green channel: 255 (maximum green)
- Blue channel: 0 (no blue)
- Alpha channel: 255 (fully opaque)

For a semi-transparent green pixel:

- Red: 0, Blue: 0, Green: 255
- Alpha: 128 (50% transparent)

### Representing an Image Tensor

Here's how to load and prepare an image for a PyTorch model:

```python
import torch
from torchvision import transforms 
from PIL import Image

def prepare_image(image_path):
    # Load the image
    raw_image = Image.open(image_path)
    
    # Define preprocessing transformations
    preprocess = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])
    
    # Apply transformations
    input_tensor = preprocess(raw_image)
    
    # Add batch dimension
    input_batch = input_tensor.unsqueeze(0)
    return input_batch
```

`PIL Image.open()` reads the image file, decompresses it into pixel values, and then applies a series of transformations. These transforms resize and crop the image to a standard size, convert the pixel values to tensors, and normalize the RGB channels to ML-friendly values (mean-centered and standardized).

### Representing Text as Tensors

Here's how to tokenize and prepare text for a BERT model:

```python
from transformers import BertTokenizer, BertModel
import torch

def process_text(text):
    # Load pre-trained model and tokenizer
    model = BertModel.from_pretrained('bert-base-uncased')
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Set model to evaluation mode
    model.eval()
    
    # Tokenize and encode the text
    encoded = tokenizer(
        text, 
        padding=True, 
        truncation=True,
        return_tensors='pt'
    )
    
    # Get model output
    with torch.no_grad():
        output = model(**encoded)
    
    return output
```

### Tensors Out of a Model

As noted earlier, the power of tensors is in their consistency—regardless of what type of data you pass *into* a model, when they're tensors, you can be consistent in your coding interface. The same applies for tensors *out* of a model.

For example, consider a dataset like `ImageNet` that contains 15 million images in over 21,000 classes. When you design a model to recognize images in this dataset, you'll need over 21,000 output neurons, each of which gives you a percentage likelihood that the image is of the representative class. For instance, if neuron 0 represents "goldfish," the value coming out of it when you do inference will be the probability that the image contains a goldfish.

Instead of outputting the classification directly, the model exposes the values of *each* of its output neurons. These values are often called *logits*. This list of values is a 1D vector—so a tensor is the appropriate data type.

Here's a simulated example with representative outputs from multiple images passed into the model and the list of class names:

```python
# ImageNet class labels (simplified - just a few examples)
class_names = [
    'tench', 'goldfish', 'great white shark', 'tiger shark', 'hammerhead shark',
    'electric ray', 'stingray', 'rooster', 'hen', 'ostrich', 'brambling',
    'goldfinch', 'house finch', 'junco', 'indigo bunting', 'robin', 'bulbul',
    'jay', 'magpie', 'chickadee'
]
 
# Simulate model output for demonstration
# This would normally come from model(input_tensor)
example_output = torch.tensor([
    [ 1.2,  4.5, -0.8,  2.1,  0.3,  # First image predictions
     -1.5,  0.9,  3.2, -0.4,  1.1,
      0.5, -0.2,  1.8,  0.7, -1.0,
      2.8,  1.6, -0.6,  0.4,  1.3],
    [-0.5,  5.2,  0.3,  1.4, -0.8,  # Second image predictions
      0.9,  1.2,  2.8,  0.6,  1.5,
     -1.1,  0.4,  2.1,  0.2, -0.7,
      1.9,  0.8, -0.3,  1.6,  0.5]
])
```

Because the output is *tensors*, we can use many of the functions built into PyTorch that are optimized for tensors. When dealing with the output values, we want to find the best predictions and limit them to a manageable range. Softmax is perfect for converting raw output into probabilities, and TopK is used to pick the best *k* values.

Here's an example using Softmax and TopK functions that work with tensors, regardless of their dimensionality:

```python
def interpret_output(output_tensor, top_k=5):
    # Apply softmax to convert logits to probabilities
    probabilities = torch.nn.functional.softmax(output_tensor, dim=1)
 
    # Get top k probabilities and class indices
    top_probs, top_indices = torch.topk(probabilities, k=top_k)
 
    # Convert to numpy for easier handling
    top_probs = top_probs.numpy()
    top_indices = top_indices.numpy()
 
    return top_probs, top_indices
```

The values can then be converted to NumPy arrays so that other code—like printing out the values—will work more easily.

Here's the output after using Softmax and TopK to interpret the data:

```python
Image 1 Predictions:
------------------------
Raw logits (first 5): [1.2000000476837158, 4.5, -0.800000011920929, 
                       2.0999999046325684, 0.30000001192092896]
 
Top 5 Predictions:
1. goldfish: 52.3%
2. rooster: 14.2%
3. robin: 9.5%
4. tiger shark: 4.7%
5. house finch: 3.5%
```

TorchServe is PyTorch's official serving framework designed for production deployment of deep learning models. It provides high-performance inference capabilities with built-in support for model versioning, metrics collection, and scalable deployment across multiple workers and GPUs. 

**Key Features:**

- Multi-model serving: Deploy and manage multiple models simultaneously
- RESTful APIs: Easy integration with web applications and microservices
- Model versioning: Manage different versions of models in production
- A/B testing: Compare model performance with built-in support
- Metrics and logging: Monitor model performance and system health
- Custom handlers: Extend functionality for preprocessing and postprocessing

**Basic Usage Example:**

```bash
# Create a model archive
torch-model-archiver --model-name resnet18 \
  --version 1.0 \
  --model-file model.py \
  --serialized-file resnet18.pth \
  --handler image_classifier

# Start TorchServe
torchserve --start --model-store model_store --models resnet18=resnet18.mar

# Make predictions
curl http://localhost:8080/predictions/resnet18 -T image.jpg
```

TorchServe is particularly well-suited for production environments where you need reliable, scalable model serving with minimal operational overhead.

## Defining and Training a Model

First, define a simple linear model:

```python
import torch.nn as nn

class SimpleLinearModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.linear = nn.Linear(1, 1)
    
    def forward(self, x):
        return self.linear(x)
```

Import the model and train it:

```python
import torch
import torch.optim as optim
from linear import SimpleLinearModel

def train_model():
    model = SimpleLinearModel()
    optimizer = optim.SGD(model.parameters(), lr=0.001)
    criterion = nn.MSELoss()
    
    # Training data
    xs = torch.tensor([[-1.0], [0.0], [1.0], [2.0], [3.0], [4.0]],
                      dtype=torch.float32)
    ys = torch.tensor([[-3.0], [-1.0], [1.0], [3.0], [5.0], [7.0]],
                      dtype=torch.float32)
    
    # Training loop
    for _ in range(100):
        optimizer.zero_grad()
        outputs = model(xs)
        loss = criterion(outputs, ys)
        loss.backward()
        optimizer.step()
    
    return model

# Train and save the model
model = train_model()
torch.save(model.state_dict(), "model.pth")
```

After training the model, it's saved as a `model.pth` file. The `model.state_dict()` method saves the current state of the trained model, which includes all the learned parameters.

## Creating the Handler File

Once you've trained and saved the model, you'll need to create a handler file. The handler does the heavy lifting of serving inference—it loads your model, handles data preprocessing, performs inference, and handles any postprocessing to turn the inferred values back into usable data.

**Example Handler Implementation:**

```python
from ts.torch_handler.base_handler import BaseHandler
import torch
import logging

logger = logging.getLogger(__name__)

class ModelHandler(BaseHandler):
    def __init__(self):
        super().__init__()
        self.initialized = False
        logger.info("ModelHandler initialized")
    
    def initialize(self, context):
        self.manifest = context.manifest
        properties = context.system_properties
        model_dir = properties.get("model_dir")
        
        # Load the model
        self.device = torch.device(
            "cuda:" + str(properties.get("gpu_id"))
            if torch.cuda.is_available()
            else "cpu"
        )
        
        # Load model architecture and weights
        self.model = SimpleLinearModel()
        self.model.load_state_dict(
            torch.load(f"{model_dir}/model.pth", map_location=self.device)
        )
        self.model.to(self.device)
        self.model.eval()
        
        self.initialized = True
    
    def preprocess(self, data):
        # Convert input data to tensor
        input_data = data[0].get("body")
        if isinstance(input_data, dict):
            input_data = input_data.get("data")
        
        tensor = torch.FloatTensor([float(input_data)])
        return tensor.to(self.device)
    
    def inference(self, data):
        with torch.no_grad():
            output = self.model(data)
        return output
    
    def postprocess(self, data):
        return [data.item()]
```

## Creating the Model Archive

Use the `torch-model-archiver` tool to package your model, handler, and dependencies into a deployable archive:

```bash
torch-model-archiver \
  --model-name simple_linear \
  --version 1.0 \
  --model-file linear.py \
  --serialized-file model.pth \
  --handler handler.py \
  --export-path model_store
```

This creates a `.mar` (Model Archive) file that contains everything TorchServe needs to serve your model.

## Starting the TorchServe Server

After creating your model archive, start the TorchServe server:

```bash
torchserve \
  --start \
  --model-store model_store \
  --ts-config config/config.properties \
  --disable-token-auth \
  --models simple_linear=simple_linear.mar
```

The server will now be running and ready to accept inference requests at `http://localhost:8080`.

## Making Predictions

Once the server is running, you can make predictions using HTTP requests:

```bash
curl -X POST http://localhost:8080/predictions/simple_linear \
  -H "Content-Type: application/json" \
  -d '{"data": 10.0}'
```

This will return the model's prediction for the input value.

---

## Using Pre-trained Models from PyTorch Hub

PyTorch Hub provides access to pre-trained models that you can use directly without training from scratch. Here's how to load and use a ResNet-50 model for image classification:

```python
import torch
from PIL import Image
from torchvision import transforms

# Load pre-trained ResNet-50 model
model = torch.hub.load("pytorch/vision:v0.20.1", 'resnet50', pretrained=True)
model.eval()

# Load and preprocess the image
image_path = "example.jpg"
image = Image.open(image_path).convert('RGB')

# Define preprocessing transformations
preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225]),
])

# Prepare input tensor
input_tensor = preprocess(image)
input_batch = input_tensor.unsqueeze(0)

# Move model and input to GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
input_batch = input_batch.to(device)

# Perform inference
with torch.no_grad():
    output = model(input_batch)

# Get predicted class
_, predicted_idx = torch.max(output, 1)
```

The model will output class predictions that you can map to ImageNet labels to identify what object is in the image.

## Fine-Tuning a Large Language Model (LLM)

This section demonstrates how to fine-tune a pre-trained BERT model for sentiment classification using the IMDB dataset and the Hugging Face Transformers library.

### 1. Import Required Libraries

```python
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorWithPadding
)
import evaluate
import numpy as np
```

### 2. Load Dataset and Model

```python
# Load the IMDB dataset
dataset = load_dataset("imdb")

# Define the model name and load the pre-trained model
model_name = "bert-base-uncased"
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
tokenizer = AutoTokenizer.from_pretrained(model_name)
```

### 3. Preprocess the Data

```python
# Define preprocessing function
def preprocess_data(examples):
    return tokenizer(examples['text'], padding=True, truncation=True, max_length=512)

# Tokenize the dataset
tokenized_dataset = dataset.map(preprocess_data, batched=True, remove_columns=dataset["train"].column_names)
```

### 4. Understanding DataCollator

The `DataCollatorWithPadding` is a utility class that dynamically pads batches of tokenized inputs to the same length during training. This is important because:

- It enables efficient batching by padding sequences to match the longest sequence in each batch
- It reduces memory usage compared to padding all sequences to a fixed maximum length
- It automatically handles attention masks to ignore padding tokens during model training

```python
# Create data collator
data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
```

### 5. Define Evaluation Metrics

```python
metric = evaluate.load("accuracy")

def compute_metrics(eval_pred):
    predictions, labels = eval_pred
    predictions = np.argmax(predictions, axis=1)
    return metric.compute(predictions=predictions, references=labels)
```

### 6. Configure Training Arguments

```python
training_args = TrainingArguments(
    output_dir="./results",
    learning_rate=2e-5,
    per_device_train_batch_size=32,
    per_device_eval_batch_size=8,
    num_train_epochs=3,
    weight_decay=0.01,
    logging_dir='./logs',
    logging_steps=500,
    evaluation_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="accuracy",
    push_to_hub=False,
    gradient_accumulation_steps=4,
    gradient_checkpointing=True,
    report_to="none",
    fp16=True
)
```

### 7. Initialize the Trainer

```python
trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=tokenized_dataset["train"],
    eval_dataset=tokenized_dataset["test"],
    tokenizer=tokenizer,
    data_collator=data_collator,
    compute_metrics=compute_metrics,
)
```

### 8. Train and Evaluate

```python
# Train the model
trainer.train()

# Evaluate the model
trainer.evaluate()
```

### 9. Save the Model

```python
# Save the fine-tuned model
trainer.save_model("./final_model")
```

### 10. Making Predictions

After training, you can use the fine-tuned model to make predictions on new text:

```python
from transformers import pipeline

# Load the saved model for inference
classifier = pipeline("sentiment-analysis", model="./final_model", tokenizer=tokenizer)

# Make predictions
texts = [
    "This movie was absolutely fantastic! I loved every minute of it.",
    "Terrible film, complete waste of time."
]

predictions = classifier(texts)
for text, pred in zip(texts, predictions):
    print(f"Text: {text}")
    print(f"Prediction: {pred['label']}, Score: {pred['score']:.4f}\n")
```

Now we will try to prompt tune an LLM as its computialnly way more efficnet than fine tuniung it 

```
dataset = load_dataset("imdb")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
max_length = 512
num_virtual_tokens = 20

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length - num_virtual_tokens
    )
```

```
train_size = 5000
np.random.seed(42)
train_indices = np.random.choice(len(dataset["train"]), train_size,
                                                        replace=False)
test_indices = np.random.choice(len(dataset["test"]), train_size, replace=False)

tokenized_train = dataset["train"].map(tokenize_function, batched=True)
tokenized_test = dataset["test"].map(tokenize_function, batched=True)
```

creatin g the dataloaders

tokenizer_train= tokenized_train.sleect(train_indicies)

tokenized_test= tokenized_test.slectA(test_indicies)

Then, we’ll set the format of the data that we’re interested in. There may be many columns in a dataset, but you won’t use them all for training. In this case, we’ll want the `input_ids`, which are the tokenized versions of our input content; the `attention_mask`, which is a set of vectors that tells us which tokens in the `input_ids` we should be interested in (this has the effect of filtering out padding or other nonsemantic tokens); and the label:

**`tokenized_train.set_format(type="torch", columns=["input_ids", 
                                                  "attention_mask", "label"])
tokenized_test.set_format(type="torch", columns=["input_ids", 
                                                 "attention_mask", "label"])`**

train_loader= DataLoader(tokenized_train, batch_szie=32, shuffle=TYrte)

test_laoder= dataLoader(tokenized_test,batch_szie=128)

model= PromptTuningBert(num_virtual_tokens= num_virtual_toksn, max_lenggth= max)plength)

calss PromoptTuningBert(nn.module):

def **init**(self, model_name=”bert-base-uncased”, num_virtyual_tokens=50, max_length=512):

super().__init__

self.bert= Automodelfrosequnceclassication.from_p[retrfaiend(model_name, num_lables=2)

self.bert.requires_grad(Faalse)

self.n_tokesn=n_tokens=

self.max_length= max_kebgth-=num_viortual_tokesn

vocab_size= self./bert.config.vocab_size

token_ids= torch.randint(0, vocab_size, (num_virtual_tokens,))

word+embedings= self.bert.bert.emddings.word_embeddings

prompt_embeddings= word_embeddings(token_ids).unsuqeesze(0)

serl.promtp_embeddings= nn,pARTAMERTER(PROMPT_EMBDDINGS)

DEF FORWARD(SELF, input_ids, attention)_mask, kabel_None):

batch_szie= inp[ut_ids.shape[0]

```
def forward(self, input_ids, attention_mask, labels=None):
    batch_size = input_ids.shape[0]
    input_ids = input_ids[:, :self.max_length]
    attention_mask = attention_mask[:, :self.max_length]

    embeddings = self.bert.bert.embeddings.word_embeddings(input_ids)
    prompt_embeddings = self.prompt_embeddings.expand(batch_size, –1, –1)
    inputs_embeds = torch.cat([prompt_embeddings, embeddings], dim=1)

    prompt_attention_mask = torch.ones(batch_size, self.n_tokens,
                                       device=attention_mask.device)
    attention_mask = torch.cat([prompt_attention_mask, attention_mask], dim=1)

    return self.bert(
        inputs_embeds=inputs_embeds,
        attention_mask=attention_mask,
        labels=labels,
        return_dict=True
    )
```

npw for training

for _ inr ange(num_epochj)_:

wioth torch.no_grad():

for batch in tqdm(eval_dataloader, desc=’validating;):

batch={k:v for k, v in batch.items()}

labels= batchj.pop(’label’)

outputs-= model(**batch, labekls= labels)

taotak_val_l;oasS+=output.lsoss.item()

predictiopns= torch.artgmax(outputs.logiots, dim=-1)

```
avg_train_loss = total_train_loss / len(train_dataloader)
avg_val_loss = total_val_loss / len(eval_dataloader)
val_accuracy = np.mean(val_accuracy)

print(f"\nEpoch{epoch + 1}:")
print(f"Average training loss:{avg_train_loss:.4f}")
print(f"Average validation loss:{avg_val_loss:.4f}")
print(f"Validation accuracy:{val_accuracy:.4f}")
```

torch.dave(m,odel.prompt_embvedidngs, ‘imbdb_prompt_embedings:)

Here's a cleaned up and corrected version of your prompt tuning code:

```python
import torch
import torch.nn as nn
import numpy as np
from torch.utils.data import DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

# Load dataset and tokenizer
dataset = load_dataset("imdb")
tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
max_length = 512
num_virtual_tokens = 20

def tokenize_function(examples):
    return tokenizer(
        examples["text"],
        padding="max_length",
        truncation=True,
        max_length=max_length - num_virtual_tokens
    )

# Create smaller training and test sets
train_size = 5000
np.random.seed(42)
train_indices = np.random.choice(len(dataset["train"]), train_size, replace=False)
test_indices = np.random.choice(len(dataset["test"]), train_size, replace=False)

# Tokenize datasets
tokenized_train = dataset["train"].map(tokenize_function, batched=True)
tokenized_test = dataset["test"].map(tokenize_function, batched=True)

# Select subsets
tokenized_train = tokenized_train.select(train_indices)
tokenized_test = tokenized_test.select(test_indices)

# Set format for PyTorch
tokenized_train.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])
tokenized_test.set_format(type="torch", columns=["input_ids", "attention_mask", "label"])

# Create dataloaders
train_loader = DataLoader(tokenized_train, batch_size=32, shuffle=True)
test_loader = DataLoader(tokenized_test, batch_size=128)

# Define Prompt Tuning Model
class PromptTuningBert(nn.Module):
    def __init__(self, model_name="bert-base-uncased", num_virtual_tokens=20, max_length=512):
        super().__init__()
        self.bert = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)
        
        # Freeze BERT parameters
        for param in self.bert.parameters():
            param.requires_grad = False
        
        self.n_tokens = num_virtual_tokens
        self.max_length = max_length - num_virtual_tokens
        
        # Initialize prompt embeddings
        vocab_size = self.bert.config.vocab_size
        token_ids = torch.randint(0, vocab_size, (num_virtual_tokens,))
        word_embeddings = self.bert.bert.embeddings.word_embeddings
        prompt_embeddings = word_embeddings(token_ids).unsqueeze(0)
        self.prompt_embeddings = nn.Parameter(prompt_embeddings)
    
    def forward(self, input_ids, attention_mask, labels=None):
        batch_size = input_ids.shape[0]
        input_ids = input_ids[:, :self.max_length]
        attention_mask = attention_mask[:, :self.max_length]
        
        # Get input embeddings
        embeddings = self.bert.bert.embeddings.word_embeddings(input_ids)
        
        # Concatenate prompt embeddings with input embeddings
        prompt_embeddings = self.prompt_embeddings.expand(batch_size, -1, -1)
        inputs_embeds = torch.cat([prompt_embeddings, embeddings], dim=1)
        
        # Create attention mask for prompt tokens
        prompt_attention_mask = torch.ones(batch_size, self.n_tokens, device=attention_mask.device)
        attention_mask = torch.cat([prompt_attention_mask, attention_mask], dim=1)
        
        return self.bert(
            inputs_embeds=inputs_embeds,
            attention_mask=attention_mask,
            labels=labels,
            return_dict=True
        )

# Initialize model
model = PromptTuningBert(num_virtual_tokens=num_virtual_tokens, max_length=max_length)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

# Training setup
optimizer = torch.optim.AdamW(model.prompt_embeddings, lr=1e-3)
num_epochs = 3

# Training loop
for epoch in range(num_epochs):
    model.train()
    total_train_loss = 0
    
    for batch in tqdm(train_loader, desc=f'Training Epoch {epoch + 1}'):
        batch = {k: v.to(device) for k, v in batch.items()}
        labels = batch.pop('label')
        
        optimizer.zero_grad()
        outputs = model(**batch, labels=labels)
        loss = outputs.loss
        loss.backward()
        optimizer.step()
        
        total_train_loss += loss.item()
    
    # Validation
    model.eval()
    total_val_loss = 0
    val_accuracy = []
    
    with torch.no_grad():
        for batch in tqdm(test_loader, desc='Validating'):
            batch = {k: v.to(device) for k, v in batch.items()}
            labels = batch.pop('label')
            
            outputs = model(**batch, labels=labels)
            total_val_loss += outputs.loss.item()
            
            predictions = torch.argmax(outputs.logits, dim=-1)
            val_accuracy.extend((predictions == labels).cpu().numpy())
    
    avg_train_loss = total_train_loss / len(train_loader)
    avg_val_loss = total_val_loss / len(test_loader)
    val_accuracy = np.mean(val_accuracy)
    
    print(f"\nEpoch {epoch + 1}:")
    print(f"Average training loss: {avg_train_loss:.4f}")
    print(f"Average validation loss: {avg_val_loss:.4f}")
    print(f"Validation accuracy: {val_accuracy:.4f}")

# Save prompt embeddings
torch.save(model.prompt_embeddings, 'imdb_prompt_embeddings.pt')
```

**Key improvements:**

- Fixed all typos and syntax errors
- Added proper imports
- Corrected method calls (`select`, `DataLoader`, etc.)
- Added device handling for GPU/CPU
- Fixed the parameter freezing logic
- Added optimizer setup
- Completed the training loop with proper forward and backward passes
- Fixed file save syntax

Here's a comprehensive breakdown of the prompt tuning code:

## Core Concept: Prompt Tuning vs. Traditional Fine-tuning

Traditional fine-tuning updates all 110M+ parameters in BERT. Prompt tuning freezes BERT entirely and only trains a small set of "virtual tokens" (soft prompts) prepended to inputs. This reduces trainable parameters from ~110M to ~15K while maintaining competitive performance.

## Detailed Code Walkthrough

### 1. Dataset Preparation

- **Loading**: Uses the IMDB dataset (movie reviews with positive/negative sentiment)
- **Tokenization function**: Converts text to token IDs with padding and truncation. Crucially, it uses `max_length - num_virtual_tokens` to reserve space for the prompt embeddings that will be prepended
- **Subset selection**: Uses 5,000 random samples (instead of full 25K) for faster training during experimentation
- **Format conversion**: Converts to PyTorch tensors and creates DataLoaders with batch sizes of 32 (train) and 128 (test)

### 2. PromptTuningBert Architecture

**Initialization (`__init__`)**:

- Loads pre-trained BERT with a classification head (2 labels for positive/negative)
- Freezes all BERT parameters using `param.requires_grad = False` - this is critical because we only want to train the prompts
- Stores `max_length` adjusted for virtual tokens (512 - 20 = 492)
- **Prompt initialization**: Creates 20 random token IDs from BERT's vocabulary, gets their embeddings from BERT's word embedding layer, and wraps them as trainable `nn.Parameter`. Shape: (1, 20, 768) where 768 is BERT's hidden dimension

**Forward Pass**:

- Truncates input to `max_length` (492 tokens) to ensure total length with prompts doesn't exceed 512
- Retrieves embeddings for input tokens using BERT's word embedding layer
- Expands prompt embeddings to match batch size: (1, 20, 768) → (batch_size, 20, 768)
- Concatenates prompts before input: (batch_size, 20, 768) + (batch_size, 492, 768) → (batch_size, 512, 768)
- Extends attention mask similarly: 20 ones for prompts + original mask → full 512-length mask
- Passes concatenated embeddings (not token IDs) directly to BERT using `inputs_embeds` parameter

### 3. Training Loop Details

**Optimizer setup**:

- Only optimizes `model.prompt_embeddings` - approximately 15,360 parameters (20 × 768)
- Uses AdamW with learning rate 1e-3 (higher than typical BERT fine-tuning since we're training from scratch embeddings)

**Training phase**:

- Moves batches to GPU/CPU device
- Pops labels from batch dict (BERT expects `labels` as separate argument)
- Forward pass computes cross-entropy loss automatically via BERT's classification head
- Backward pass updates only the 20 prompt token embeddings
- Accumulates loss for monitoring

**Validation phase**:

- Sets model to eval mode (though only affects dropout/batch norm, which are in frozen BERT)
- Disables gradients with `torch.no_grad()` for efficiency
- Computes predictions by taking argmax of logits (2-dimensional output)
- Calculates accuracy by comparing predictions to true labels

**Saving**:

- Saves only the learned prompt embeddings (~15KB file) rather than entire model (~400MB+)
- To use later, load these embeddings and plug them into a fresh frozen BERT model

## Why This Approach Works

The learned prompt embeddings function as continuous, task-specific instructions. Unlike discrete text prompts ("Classify this sentiment:"), soft prompts can optimize any embedding values. BERT learns to interpret these 20 vectors as context that guides it toward correct sentiment classification, despite never updating its own weights.

## Key Advantages

- **Parameter efficiency**: Train 0.014% of parameters vs. full fine-tuning
- **Storage efficiency**: Store one base model + tiny prompt files for multiple tasks
- **Training speed**: Faster backward pass since most parameters frozen
- **Modularity**: Swap prompt embeddings to switch tasks instantly

## Inference with Prompt Tuning

Now that we've trained our prompt embeddings, let's create an inference class to use them for predictions.

### Complete Inference Class

```python
import torch
from transformers import BertForSequenceClassification, BertTokenizer

class PromptTunedBERTInference:
    def __init__(self, prompt_path='imdb_prompt_embeddings.pt', model_name='bert-base-uncased'):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = BertTokenizer.from_pretrained(model_name)
        self.model = BertForSequenceClassification.from_pretrained(model_name, num_labels=2)
        self.model.to(self.device)
        self.model.eval()
        
        # Load trained prompt embeddings
        self.prompt_embeddings = torch.load(prompt_path, map_location=self.device)
        
        # Freeze all model parameters
        for param in self.model.parameters():
            param.requires_grad = False
    
    def predict(self, text):
        # Tokenize input, reserving space for prompt embeddings
        inputs = self.tokenizer(
            text,
            truncation=True,
            padding=True,
            max_length=512 - self.prompt_embeddings.shape[1],
            return_tensors='pt'
        )
        
        # Move inputs to device
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            # Get embeddings for input tokens
            embeddings = self.model.bert.embeddings.word_embeddings(inputs['input_ids'])
            
            batch_size = embeddings.shape[0]
            
            # Expand prompt embeddings to match batch size
            prompt_embeds = self.prompt_embeddings.expand(batch_size, -1, -1).to(self.device)
            
            # Concatenate prompt embeddings with input embeddings
            inputs_embeds = torch.cat([prompt_embeds, embeddings], dim=1)
            
            # Create attention mask for prompt tokens
            attention_mask = inputs['attention_mask']
            prompt_attention = torch.ones(
                batch_size,
                self.prompt_embeddings.shape[1],
                device=self.device
            )
            attention_mask = torch.cat([prompt_attention, attention_mask], dim=1)
            
            # Get model predictions
            outputs = self.model(
                inputs_embeds=inputs_embeds,
                attention_mask=attention_mask
            )
            
            # Convert logits to probabilities
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
            
            return {
                "prediction": outputs.logits.argmax(-1).item(),
                "confidence": probs.max(-1).values.item()
            }

# Usage example
if __name__ == "__main__":
    model = PromptTunedBERTInference()
    result = model.predict("This movie was great!")
    print(f"Prediction: {'Positive' if result['prediction'] == 1 else 'Negative'}")
    print(f"Confidence: {result['confidence']:.2f}")
```

### How the Inference Works

**Step 1: Initialization**

- Loads the pre-trained BERT model and tokenizer
- Loads the trained prompt embeddings from disk
- Freezes all model parameters (we only use the learned prompts)
- Sets model to evaluation mode

**Step 2: Tokenization**

- Tokenizes input text with truncation and padding
- Reserves space by limiting to `512 - prompt_length` tokens
- Returns token IDs and attention mask

**Step 3: Embedding Preparation**

- Converts token IDs to embeddings using BERT's word embedding layer
- Expands prompt embeddings to match batch size
- Concatenates prompt embeddings before input embeddings

**Step 4: Attention Mask Creation**

- Creates ones for prompt tokens (all should be attended to)
- Concatenates with input attention mask

**Step 5: Prediction**

- Passes combined embeddings and attention mask to BERT
- Applies softmax to convert logits to probabilities
- Returns prediction (0=negative, 1=positive) and confidence score

## Serving with Ollama

Ollama is an open-source project that simplifies downloading, running, and managing LLMs locally while handling memory management and model optimization.

- Ollama bridges the gap between cloud-based services and locally deployed models, ensuring data privacy, eliminating network latency, and enabling offline work.
- It supports popular models like Llama, Mistral, Gemma, and specialized models optimized for specific tasks.
- Models can be pulled and run with simple commands, similar to Docker containers, and are optimized for consumer hardware.

Here's a detailed step-by-step guide to using Ollama:

## Installation

**Step 1: Install Ollama**

- On macOS/Linux: Run `curl -fsSL https://ollama.com/install.sh | sh`
- On Windows: Download the installer from [ollama.com](http://ollama.com)
- Verify installation: `ollama --version`

## Downloading and Running Models

**Step 2: Pull a Model**

```bash
# Pull Llama 3.2 (3B parameters)
ollama pull llama3.2

# Or pull Mistral
ollama pull mistral

# Or pull a smaller model like Gemma
ollama pull gemma:2b

```

**Step 3: Run the Model Interactively**

```bash
# Start an interactive chat session
ollama run llama3.2

```

You can now chat with the model directly in your terminal. Type your questions and get responses. Type `/bye` to exit.

## Using Ollama with Python

**Step 4: Install the Ollama Python Library**

```bash
pip install ollama

```

**Step 5: Create a Simple Python Script**

```python
import ollama

# Single query
response = ollama.chat(model='llama3.2', messages=[
    {
        'role': 'user',
        'content': 'Why is the sky blue?'
    }
])

print(response['message']['content'])

```

**Step 6: Streaming Responses**

```python
import ollama

# Stream the response token by token
stream = ollama.chat(
    model='llama3.2',
    messages=[{'role': 'user', 'content': 'Explain quantum physics'}],
    stream=True
)

for chunk in stream:
    print(chunk['message']['content'], end='', flush=True)

```

## Advanced Usage

**Step 7: Custom System Prompts**

```python
import ollama

response = ollama.chat(
    model='llama3.2',
    messages=[
        {
            'role': 'system',
            'content': 'You are a helpful Python programming assistant.'
        },
        {
            'role': 'user',
            'content': 'How do I read a CSV file?'
        }
    ]
)

print(response['message']['content'])

```

**Step 8: Multi-turn Conversations**

```python
import ollama

conversation = [
    {'role': 'user', 'content': 'What is machine learning?'},
]

response = ollama.chat(model='llama3.2', messages=conversation)
conversation.append(response['message'])

# Continue the conversation
conversation.append({'role': 'user', 'content': 'Give me an example'})
response = ollama.chat(model='llama3.2', messages=conversation)

print(response['message']['content'])

```

## Model Management

**Step 9: List and Remove Models**

```bash
# List all downloaded models
ollama list

# Remove a model to free up space
ollama rm mistral

```

**Step 10: Create Custom Models (Modelfile)**

```bash
# Create a Modelfile
FROM llama3.2
SYSTEM You are a coding assistant specialized in Python.
PARAMETER temperature 0.7

```

```bash
# Build the custom model
ollama create my-python-assistant -f Modelfile

# Run your custom model
ollama run my-python-assistant

```

## Key Benefits

- **Privacy**: All processing happens locally - no data sent to external servers
- **Speed**: No network latency once models are downloaded
- **Offline**: Works without internet connection after initial download
- **Cost**: Free to use, no API fees
- **Customization**: Full control over model parameters and system prompts

## Building a Python Script for Novel Analysis

Let's build a Python script that uses Ollama to analyze a novel and provide detailed feedback on storylines, character development, and plot structure.

### Complete Implementation

```python
import requests
import json
from pathlib import Path
from typing import Dict, Optional

def analyze_file(filepath: str, model: str = "gemma2:2b") -> Dict:
    """
    Analyze a text file using Ollama's local LLM.
    
    Args:
        filepath: Path to the text file to analyze
        model: Ollama model to use (default: gemma2:2b)
    
    Returns:
        Dictionary containing the analysis results
    """
    # Read the file with UTF-8 encoding
    try:
        with open(filepath, 'r', encoding='utf-8') as file:
            file_content = file.read()
    except FileNotFoundError:
        raise Exception(f"File not found: {filepath}")
    except UnicodeDecodeError:
        raise Exception(f"Unable to decode file with UTF-8 encoding: {filepath}")
    
    # Ollama API endpoint
    url = "http://localhost:11434/api/generate"
    headers = {"Content-Type": "application/json"}
    
    # Prepare the prompt payload
    payload = {
        "model": model,
        "prompt": f"""You are an expert storyteller who understands story structure, nuance, and content. 
        
Attached is a novel. Please evaluate this novel for:
- Storylines and plot structure
- Character development and depth
- Emotional content and impact
- Pacing and narrative flow
- Dialogue quality
- Thematic elements

Provide an in-depth analysis that would help the author understand how their work would be received by readers and suggest specific improvements.

Novel text:
{file_content}""",
        "stream": False
    }
    
    try:
        # Make request to Ollama
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        
        # Parse the response
        result = response.json()['response']
        
        return {
            "success": True,
            "analysis": result,
            "model_used": model,
            "file_analyzed": filepath
        }
        
    except requests.exceptions.RequestException as e:
        raise Exception(f"Error making request to Ollama: {str(e)}")
    except (json.JSONDecodeError, KeyError) as e:
        raise Exception(f"Error parsing Ollama response: {str(e)}")

# Usage example
if __name__ == "__main__":
    input_path = Path("path/to/your/novel.txt")
    
    try:
        result = analyze_file(str(input_path))
        print("Analysis completed successfully!")
        print("\n" + "="*50)
        print("NOVEL ANALYSIS")
        print("="*50 + "\n")
        print(result["analysis"])
        
    except Exception as e:
        print(f"Error: {e}")

```

### Why UTF-8 Encoding is Important

**UTF-8 (Unicode Transformation Format - 8-bit)** is a character encoding standard that can represent every character in the Unicode character set. Here's why it's crucial:

- **Universal Character Support**: UTF-8 can encode over 1 million characters, including letters from all languages (English, Chinese, Arabic, emoji, etc.)
- **Backward Compatibility**: It's backward compatible with ASCII, meaning standard English text works seamlessly
- **Common Default**: Most modern text editors and systems use UTF-8 as the default encoding
- **Prevents Mojibake**: Without proper encoding specification, you might see garbled text (�) when special characters are present

**What happens without UTF-8 encoding?**

```python
# Without encoding specification - may fail on special characters
with open('novel.txt', 'r') as file:  # Uses system default encoding
    text = file.read()  # May raise UnicodeDecodeError

# With UTF-8 - handles international characters correctly
with open('novel.txt', 'r', encoding='utf-8') as file:
    text = file.read()  # Works with quotes like "these", em dashes—, etc.

```

**Common scenarios where UTF-8 matters:**

- Smart quotes: "hello" vs "hello"
- Em dashes and en dashes: — vs –
- Accented characters: café, naïve, résumé
- Non-Latin scripts: 你好, مرحبا, Привет
- Emoji and special symbols: ✓, ©, ™

By explicitly specifying `encoding='utf-8'`, you ensure your script can handle novels with international characters, proper typographic punctuation, and special symbols without errors.

## Using Generative Models with Hugging Face Diffusers

### Installation and Setup

First, install the diffusers library and configure it with your Hugging Face API:

```bash
pip install diffusers transformers accelerate
```

### Generating Images with Stable Diffusion 3.5

Here's a complete example of generating images using Stable Diffusion 3.5:

```python
import torch
from diffusers import StableDiffusion3Pipeline

# Set a seed for reproducibility
seed = 123456
generator = torch.Generator().manual_seed(seed)

# Load the Stable Diffusion 3.5 pipeline
pipe = StableDiffusion3Pipeline.from_pretrained(
    "stabilityai/stable-diffusion-3.5-medium",
    torch_dtype=torch.bfloat16
)

# Move pipeline to GPU if available
pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# Generate an image
prompt = "a photo of a teddy bear sitting on a beach at sunset"
image = pipe(
    prompt,
    num_inference_steps=40,
    generator=generator
).images[0]

# Save the generated image
image.save("teddy_bear.png")
```

### Key Parameters

- **seed**: Setting a seed ensures reproducible results across runs
- **num_inference_steps**: Higher values (40-50) produce better quality but take longer
- **torch_dtype**: Using `bfloat16` reduces memory usage while maintaining quality
- **generator**: Controls randomness for reproducible image generation
