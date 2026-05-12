import tensorflow as tf
from data import build_dataset
from optimizer import Adam


def compute_loss(model, images, labels, severities):
    label_loss_fn = tf.keras.losses.BinaryCrossentropy()
    severity_loss_fn = tf.keras.losses.MeanSquaredError()
    
    with tf.GradientTape() as tape:
        label_preds, severity_preds = model(images, training=True)
        label_loss = label_loss_fn(labels, label_preds)
        severity_preds = tf.squeeze(severity_preds, axis=-1)
        severity_loss = severity_loss_fn(severities, severity_preds)
        total_loss = label_loss + 0.5 * severity_loss
    gradients = tape.gradient(total_loss, model.trainable_variables)
    return total_loss, gradients


def custom_loop(model, data_dir, epochs, batch_size, lr, beta1, beta2, epsilon):
    dataset = build_dataset('./data/', batch_size=batch_size)
    label_acc = tf.keras.metrics.BinaryAccuracy()
    severity_acc = tf.keras.metrics.MeanAbsoluteError()
    loss_metric = tf.keras.metrics.Mean()
    label_acc_history = []
    severity_acc_history = []
    loss_history = []
    optimizer = Adam(lr, beta1, beta2, epsilon)
    for epoch in range(epochs):
        print(f"\nEpoch: {epoch}/{epochs}\n")
        for batch in dataset:
            images = batch[0]
            labels = batch[1][0]
            severities = batch[1][1]
            loss, gradients = compute_loss(model,images,labels,severities)
            optimizer.apply_gradients(zip(gradients,model.trainable_variables))
            label_pred, severity_pred = model(images, training=False)
            severity_pred = tf.squeeze(severity_pred, axis=-1)
            label_acc.update_state(labels, label_pred)
            severity_acc.update_state(severities, severity_pred)
            loss_metric.update_state(loss)
        epoch_loss = loss_metric.result()
        epoch_label_acc = label_acc.result()
        epoch_severity_acc = severity_acc.result()
        print(f"Total Loss: {epoch_loss:.4f} | Label Accuracy: {epoch_label_acc:.4f} | Severity Accuracy: {epoch_severity_acc:.4f}")
        
        loss_history.append(float(epoch_loss))
        label_acc_history.append(float(epoch_label_acc))
        severity_acc_history.append(float(epoch_severity_acc))
        
        loss_metric.reset_state()
        label_acc.reset_state()
        severity_acc.reset_state()