# Model Card

## Model Details

This model is a supervised binary classification model that predicts whether an
individual's annual income is `<=50K` or `>50K`. It uses a scikit-learn
RandomForestClassifier with 160 trees, a fixed random seed of 42, a minimum leaf
size of two, and balanced subsampling of the classes. The model is implemented
in Python with scikit-learn and is persisted with its fitted OneHotEncoder and
LabelBinarizer so that inference does not require retraining.

## Intended Use

The model is intended for educational demonstration of a machine-learning
classification workflow using the UCI Adult Census Income dataset. It can be
used to demonstrate preprocessing, model evaluation, API inference, and
performance checks across categorical data slices. It is not intended for
employment, credit, insurance, housing, public-benefit, or other decisions
about individuals.

## Training Data

The model was trained on the cleaned `data/census.csv` file from the project
starter repository. The dataset contains 32,561 records and 14 input features,
with `salary` as the target. Eight categorical features were one-hot encoded;
the remaining numeric features were passed through as numeric values. The
data was divided into 80% training data and 20% test data using a stratified
split with `random_state=42`.

## Evaluation Data

The model was evaluated on the held-out 20% test partition, containing 6,513
records. The test partition contained 4,944 `<=50K` records and 1,569 `>50K`
records. The target distribution was preserved through stratified sampling.
The training partition contained 26,048 records. The evaluation data was not
used to fit the model or preprocessing encoders.

## Metrics

Performance was measured for the positive class (`>50K`) using precision,
recall, and F1. On the held-out test data, precision was **0.6194**, recall was
**0.8253**, and F1 was **0.7077**. Precision measures the fraction of predicted
`>50K` cases that were actually `>50K`; recall measures the fraction of actual
`>50K` cases identified by the model; and F1 is their harmonic mean.

The project also generates `slice_output.txt`, which reports precision,
recall, and F1 for every observed value of each of the eight categorical
features. Slice results can vary with group size and should be interpreted
alongside each slice's support count.

## Ethical Considerations

The source dataset contains demographic attributes, including age, sex, and
race, as well as employment and relationship information. These attributes
may encode historical social and economic inequities. Model predictions can
therefore reflect biases in the source data and should not be treated as
objective assessments of an individual's worth, ability, or circumstances.
The dataset is historical and may not represent current populations or
income distributions. The model must not be used to make consequential
individual-level decisions.

## Caveats and Recommendations

The model is a course project and has not been independently audited, calibrated,
or validated on a contemporary external dataset. A high recall score does not
remove the risk of false positive predictions, and group-level slice metrics
may be unstable for categories with few observations. The model predicts an
income bracket rather than a precise income and does not provide explanations
for individual predictions. Any research use should include fresh validation,
privacy review, bias assessment, and meaningful human oversight. Predictions
should not be used as the sole basis for decisions affecting people.
