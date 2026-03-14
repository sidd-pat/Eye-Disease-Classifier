import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '1'                    # removes warnings
import tensorflow as tf
import numpy
import matplotlib.pyplot as plt
import keras
from keras import layers
from keras.layers import Conv2D,MaxPooling2D,Flatten,Dense,Dropout
import matplotlib.pyplot as plt

dataset = keras.preprocessing.image_dataset_from_directory(
    "Eye Dataset",
    image_size=(256,256),
    batch_size=32)
class_names = dataset.class_names
# print(class_names)

# for image,label in dataset.take(1):
#     plt.imshow(image[0].numpy().astype("uint8"))
#     plt.title(class_names[label[0]])
#     plt.axis("off")
#     plt.show()

# print(len(dataset))
training = dataset.take(105)
remaining = dataset.skip(105)
validation = remaining.take(13)
test = remaining.skip(13)
# print(len(training))
# print(len(test)) 

# training = training.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
# validation = validation.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)
# test = test.cache().shuffle(1000).prefetch(buffer_size=tf.data.AUTOTUNE)

resize_and_rescale = tf.keras.Sequential([
    layers.experimental.preprocessing.Resizing(256,256),
    layers.experimental.preprocessing.Rescaling(1.0/255)
    ])

data_augmentation = tf.keras.Sequential([
    layers.experimental.preprocessing.RandomFlip("horizontal_and_vertical"),
    layers.experimental.preprocessing.RandomRotation(0.2)
])

first_Mod = keras.Sequential()

first_Mod.add(Conv2D(64,(3,3),activation='relu',input_shape=(256,256,3)))
first_Mod.add(Conv2D(64,(3,3),activation='relu'))
first_Mod.add(MaxPooling2D(pool_size=(2,2)))
first_Mod.add(Dropout(0.2))

first_Mod.add(Conv2D(128,(3,3),activation='relu'))
first_Mod.add(Conv2D(128,(3,3),activation='relu'))
first_Mod.add(MaxPooling2D(pool_size=(2,2)))
first_Mod.add(Dropout(0.2))

first_Mod.add(Flatten())
first_Mod.add(Dense(128,activation='relu'))
first_Mod.add(Dropout(0.2))
first_Mod.add(Dense(len(class_names),activation='softmax'))
first_Mod.build(input_shape=(32,256,256,3))
first_Mod.summary()

first_Mod.compile(
    optimizer='adam',
    loss=tf.keras.losses.SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

first_Mod.fit(
    training,
    epochs=5,
    batch_size=32,
    validation_data=validation,
    verbose=1
)

first_Mod.save("first.h5")