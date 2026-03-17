from abc import ABC, abstractmethod

# -----------------------------
# ModelConfig (Composition)
# -----------------------------
class ModelConfig:
    def __init__(self, model_name, learning_rate=0.01, epochs=10):
        self.model_name = model_name
        self.learning_rate = learning_rate
        self.epochs = epochs

    def __repr__(self):
        return f"[Config] {self.model_name} | lr={self.learning_rate} | epochs={self.epochs}"


# -----------------------------
# BaseModel (Abstraction)
# -----------------------------
class BaseModel(ABC):
    model_count = 0  # Class attribute

    def __init__(self, config: ModelConfig):
        self.config = config  # Composition
        BaseModel.model_count += 1

    @abstractmethod
    def train(self, data):
        pass

    @abstractmethod
    def evaluate(self, data):
        pass


# -----------------------------
# Linear Regression Model
# -----------------------------
class LinearRegressionModel(BaseModel):
    def __init__(self, config: ModelConfig):
        super().__init__(config)  # super()

    def train(self, data):
        print(f"{self.config.model_name}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        print(f"{self.config.model_name}: Evaluation MSE = 0.042")


# -----------------------------
# Neural Network Model
# -----------------------------
class NeuralNetworkModel(BaseModel):
    def __init__(self, config: ModelConfig, layers):
        super().__init__(config)
        self.layers = layers  # Extra attribute

    def train(self, data):
        print(f"{self.config.model_name} {self.layers}: Training on {len(data)} samples "
              f"for {self.config.epochs} epochs (lr={self.config.learning_rate})")

    def evaluate(self, data):
        print(f"{self.config.model_name}: Evaluation Accuracy = 91.5%")


# -----------------------------
# DataLoader (Aggregation)
# -----------------------------
class DataLoader:
    def __init__(self, data):
        self.data = data

    def get_data(self):
        return self.data


# -----------------------------
# Trainer (Polymorphism)
# -----------------------------
class Trainer:
    def __init__(self, model: BaseModel, dataloader: DataLoader):
        self.model = model
        self.dataloader = dataloader  # Aggregation

    def run(self):
        data = self.dataloader.get_data()
        print(f"--- Training {self.model.config.model_name} ---")
        self.model.train(data)      # Polymorphism
        self.model.evaluate(data)   # Polymorphism


# -----------------------------
# Main Execution
# -----------------------------
if __name__ == "__main__":
    # Create dataset
    data = [1, 2, 3, 4, 5]
    dataloader = DataLoader(data)

    # Create configs
    config1 = ModelConfig("LinearRegression", learning_rate=0.01, epochs=10)
    config2 = ModelConfig("NeuralNetwork", learning_rate=0.001, epochs=20)

    print(config1)
    print(config2)

    # Create models
    model1 = LinearRegressionModel(config1)
    model2 = NeuralNetworkModel(config2, layers=[64, 32, 1])

    print(f"Models created: {BaseModel.model_count}")

    # Train models
    trainer1 = Trainer(model1, dataloader)
    trainer2 = Trainer(model2, dataloader)

    trainer1.run()
    trainer2.run()