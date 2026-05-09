from train import custom_loop
from model import build_model

model = build_model()
custom_loop(model,'./data/',10,64,0.001,0.9,0.99,1e-7)