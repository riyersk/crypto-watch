"""Point-in-time feature store.

Offline (``feature_store.offline``): features computed from the raw archive as
known at any moment, for training and backtests. Online
(``feature_store.online``): the latest feature window per coin in Redis, for
serving. ``feature_store.materialize`` fills the online store with the same
offline code, so serving sees exactly the features training did.
"""

# Hours of feature rows kept per coin in the online store. Matches the model's
# default sequence length (model.train.TrainConfig.seq_len).
WINDOW_BARS = 24
