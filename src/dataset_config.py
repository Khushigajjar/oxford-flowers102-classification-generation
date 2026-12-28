"""Shared Oxford Flowers 102 subset configuration for FloraAI."""

# Team-selected 12-class scope, using Oxford's original one-based class IDs.
SELECTED_CLASS_IDS = (5, 6, 7, 8, 10, 47, 50, 54, 71, 73, 74, 83)
CLASS_ID_TO_NAME = {
    5: "english marigold",
    6: "tiger lily",
    7: "moon orchid",
    8: "bird of paradise",
    10: "globe thistle",
    47: "marigold",
    50: "common dandelion",
    54: "sunflower",
    71: "gazania",
    73: "water lily",
    74: "rose",
    83: "hibiscus",
}
CLASS_ID_TO_LABEL = {class_id: label for label, class_id in enumerate(SELECTED_CLASS_IDS)}
LABEL_TO_CLASS_ID = {label: class_id for class_id, label in CLASS_ID_TO_LABEL.items()}
LABEL_TO_NAME = {label: CLASS_ID_TO_NAME[class_id] for class_id, label in CLASS_ID_TO_LABEL.items()}
