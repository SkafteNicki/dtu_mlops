import optuna

if __name__ == "__main__":
    storage = ...  # fill in this
    study = optuna.load_study(study_name=..., storage=storage)  # fill in the name of your study

    # which hyperparameters mattered the most?
    figure = ...  # fill in this
    figure.write_html("importance.html")

    # which values of them worked well?
    figure = ...  # fill in this
    figure.write_html("values.html")
