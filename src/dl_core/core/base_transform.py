"""Base class for image transform strategies."""

from abc import ABC, abstractmethod

import albumentations as A


class BaseTransform(ABC):
    """Base class for all transform strategies.

    Transforms control data augmentation pipelines for training and testing.
    """

    def __init__(self, **kwargs):
        """Initialize transform strategy.

        Args:
            **kwargs: Configuration parameters for the transform
        """
        self.config = kwargs
        self.height = kwargs.get("height", 224)
        self.width = kwargs.get("width", 224)

        # Setup transforms
        self.train_transforms = self.create_train_transforms()
        self.test_transforms = self.create_test_transforms()

        validation_transforms = self.create_validation_transforms()
        if validation_transforms is None:
            self.validation_transforms = self.test_transforms
        else:
            self.validation_transforms = validation_transforms

    def initialize_worker(self, worker_id: int, seed: int) -> None:
        """Reset private random streams, including those of nested transforms."""
        pipelines = (self.train_transforms, self.validation_transforms, self.test_transforms)
        for pipeline in {id(item): item for item in pipelines}.values():
            if hasattr(pipeline, "set_random_seed"):
                pipeline.set_random_seed(seed)

    @abstractmethod
    def create_train_transforms(self) -> A.Compose:
        """Create training transforms.

        Returns:
            Albumentations compose pipeline for training
        """
        pass

    @abstractmethod
    def create_test_transforms(self) -> A.Compose:
        """Create test transforms.

        Returns:
            Albumentations compose pipeline for testing
        """
        pass

    def create_validation_transforms(self) -> A.Compose | None:
        """Create validation transforms.

        Returns:
            Albumentations compose pipeline, or None to reuse test transforms.
        """
        return None

    def get_transforms(self, split: str) -> A.Compose:
        """Get transforms for the specified split.

        Args:
            split: Dataset split ('train', 'val', or 'test')

        Returns:
            Appropriate transform pipeline
        """
        if split == "train":
            return self.train_transforms
        elif split == "test":
            return self.test_transforms
        elif split == "validation":
            return self.validation_transforms
        else:
            raise ValueError(f"Unknown split: {split}")

    def apply(self, image, split: str = "train"):
        """Apply transforms to image.

        Args:
            image: Input image
            split: Dataset split

        Returns:
            Transformed image
        """
        transforms = self.get_transforms(split)
        return transforms(image=image)["image"]

    def __call__(self, image, split: str = "train"):
        """Apply transforms to image.

        Args:
            image: Input image
            split: Dataset split

        Returns:
            Transformed image
        """
        return self.apply(image, split)
