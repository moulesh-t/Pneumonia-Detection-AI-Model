import tensorflow as tf

def get_file_paths(data_dir :str):
    paths = tf.data.Dataset.list_files(data_dir+'train/**/*.jpeg', shuffle=False)
    paths = [path.numpy().decode('utf-8') for path in paths]
    labels =[]
    for path in paths:
        if 'pneumonia' in path.lower():
            labels.append(1)
        else:
            labels.append(0)
    return paths,labels

def load_image(path :str, label :int) -> tuple:
    image = tf.io.read_file(path)
    image = tf.image.decode_jpeg(image, channels=1)
    image = tf.image.resize(image, [224,224])
    image = image /255.0
    severity = tf.reduce_mean(image)
    return image, (tf.cast(label, tf.float32), severity)

def build_dataset(data_dir :str, batch_size: int) -> tuple:
    paths, labels = get_file_paths(data_dir)
    data = tf.data.Dataset.from_tensor_slices((paths,labels))
    data = data.map(lambda path, label: load_image(path, label),num_parallel_calls=tf.data.AUTOTUNE)
    data = data.cache().shuffle(buffer_size=10000).batch(batch_size).prefetch(buffer_size=10000)
    return data


dataset = build_dataset('./data/', 32)
for batch in dataset.take(1):
    images = batch[0]
    labels = batch[1][0]
    severities = batch[1][1]
    print(images.shape)
    print(labels.shape)
    print(severities.shape)