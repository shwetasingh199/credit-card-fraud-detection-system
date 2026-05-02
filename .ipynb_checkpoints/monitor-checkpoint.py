def log_prediction(prob):
    with open("logs.txt", "a") as f:
        f.write(f"{prob}\n")