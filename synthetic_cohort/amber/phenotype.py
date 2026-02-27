import numpy as np
import random
import matplotlib.pyplot as plt

# Define the TumorCell class
class TumorCell:
    def __init__(self, cell_id, phenotype, position):
        self.cell_id = cell_id
        self.phenotype = phenotype  # Assigned phenotype (e.g., "fast-growing", "slow-growing")
        self.position = position  # Spatial coordinates (x, y)
        self.proliferation_rate = 0
        self.migration_rate = 0
        self.metabolism = ""
        self.immune_evasion = False
        self.initialize_phenotype()

    def initialize_phenotype(self):
        """Assign properties based on phenotype"""
        phenotype_properties = {
            "fast-growing": (1.2, 0.8, "glycolysis", True),
            "slow-growing": (0.5, 0.2, "oxidative phosphorylation", False),
            "cancer stem cell": (0.7, 0.5, "adaptive metabolism", True),
            "hypoxic": (0.6, 0.4, "anaerobic respiration", False),
            "immune-responsive": (0.7, 0.3, "immune-modulated", False),
            "fibroblast-associated": (0.8, 0.6, "stromal interaction", False),
        }

        if self.phenotype in phenotype_properties:
            (self.proliferation_rate, self.migration_rate, self.metabolism, self.immune_evasion) = phenotype_properties[self.phenotype]

    def divide(self):
        """Simulates cell division based on proliferation rate"""
        if random.random() < self.proliferation_rate:  # Probability check
            return TumorCell(
                cell_id=random.randint(1000, 9999),
                phenotype=self.phenotype,
                position=(
                    self.position[0] + np.random.uniform(-1, 1),
                    self.position[1] + np.random.uniform(-1, 1),
                ),
            )
        return None

    def move(self):
        """Updates cell position based on migration rate"""
        self.position = (
            self.position[0] + np.random.uniform(-self.migration_rate, self.migration_rate),
            self.position[1] + np.random.uniform(-self.migration_rate, self.migration_rate),
        )

    def __repr__(self):
        return f"Cell {self.cell_id} ({self.phenotype}): Pos {self.position}, Prolif {self.proliferation_rate}"


# Total number of initial tumor cells
total_initial_cells = 200

# Define proportions of different phenotypes
phenotype_distribution = {
    "fast-growing": 30,
    "slow-growing": 20,
    "cancer stem cell": 10,
    "hypoxic": 15,
    "immune-responsive": 10,
    "fibroblast-associated": 5,
}

# Define tumor center and radius
tumor_center = (50, 50)
tumor_radius = 5

# Generate tumor cell population within the radius
tumor_population = []
cell_id_counter = 1

for phenotype, percentage in phenotype_distribution.items():
    count = int((percentage / 100) * total_initial_cells)  # Calculate cell count
    for _ in range(count):
        # Generate a random position within the radius
        angle = random.uniform(0, 2 * np.pi)  # Random angle
        radius = tumor_radius * np.sqrt(random.uniform(0, 1))  # Ensures uniform distribution

        x_position = tumor_center[0] + radius * np.cos(angle)
        y_position = tumor_center[1] + radius * np.sin(angle)

        tumor_population.append(
            TumorCell(
                cell_id=cell_id_counter,
                phenotype=phenotype,
                position=(x_position, y_position),
            )
        )
        cell_id_counter += 1


# Print first few cells
for cell in tumor_population[:10]:
    print(cell)

# Define colors for each phenotype
phenotype_colors = {
    "fast-growing": "red",
    "slow-growing": "blue",
    "cancer stem cell": "purple",
    "hypoxic": "orange",
    "immune-responsive": "cyan",
    "fibroblast-associated": "green",
}


def plot_tumor_cells(tumor_population, step, filename=None):
    """Plot all tumor cells together in one figure with different colors based on phenotype"""
    plt.figure(figsize=(8, 6))

    for phenotype, color in phenotype_colors.items():
        # Filter cells by phenotype
        x_positions = [cell.position[0] for cell in tumor_population if cell.phenotype == phenotype]
        y_positions = [cell.position[1] for cell in tumor_population if cell.phenotype == phenotype]
        plt.scatter(x_positions, y_positions, c=color, label=phenotype, alpha=0.7, edgecolors="none")

    # Set axis limits
    plt.xlim(0, 100)
    plt.ylim(0, 100)

    plt.title(f"Tumor Cell Spatial Distribution (Step {step})")
    plt.xlabel("X Position")
    plt.ylabel("Y Position")
    plt.legend()

    # Save the figure if a filename is provided
    if filename:
        plt.savefig(filename, dpi=300)  # Save as high-resolution image
        plt.close()  # Close the figure to avoid displaying it
    else:
        plt.show()  # Show the plot if no filename is provided


# Number of simulation steps
time_steps = 10  # Set to 10 since we save 10 images

for t in range(1, time_steps + 1):  # Start from 1 to 10
    new_cells = []
    for cell in tumor_population:
        cell.move()
        new_cell = cell.divide()
        if new_cell:
            new_cells.append(new_cell)

    tumor_population.extend(new_cells)

    print(f"Step {t}: Tumor Population Size = {len(tumor_population)}")

    # Save images at every step from 1 to 10
    filename = f"tumor_distribution_step{t}.png"
    plot_tumor_cells(tumor_population, t, filename=filename)

