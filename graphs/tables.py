import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

# Set the style
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman']
plt.rcParams['axes.labelsize'] = 12
plt.rcParams['axes.titlesize'] = 14
plt.rcParams['xtick.labelsize'] = 10
plt.rcParams['ytick.labelsize'] = 10

# Table 1: Summary of Training Performance
def create_summary_table():
    # Data
    data = {
        'Dataset': ['Audio/Spectrogram', 'Camera Trap Animal ID'],
        'Rounds': [20, 30],
        'Training Time (s)': [4970.58, 16496.43],
        'Final Distributed Accuracy': [94.96, 93.82],
        'Final Centralized Accuracy': [87.65, 69.92]
    }
    
    df = pd.DataFrame(data)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    
    # Color header row
    for i, key in enumerate(df.columns):
        cell = table[(0, i)]
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4472C4')
    
    # Add alternating row colors
    for i in range(len(df)):
        for j in range(len(df.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#E9EDF4')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('table1_summary.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Table 1 (Summary of Training Performance) saved as 'table1_summary.png'"

# Table 2: Accuracy Progression (FIXED)
def create_accuracy_progression_table():
    # Data with shorter dataset names
    rounds = [5, 10, 15, 20, 25, 30]
    
    data = {
        'Dataset': ['Audio (Dist.)', 'Audio (Cent.)', 
                   'Camera (Dist.)', 'Camera (Cent.)'],
        'Round 5': [69.86, 63.70, 67.35, 55.04],
        'Round 10': [89.61, 81.56, 83.42, 62.04],
        'Round 15': [93.83, 86.58, 93.32, 68.51],
        'Round 20': [94.96, 87.65, 92.46, 68.65],
        'Round 25': ['-', '-', 97.00, 72.44],
        'Round 30': ['-', '-', 93.82, 69.92]
    }
    
    df = pd.DataFrame(data)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',  # Center align all cells
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    
    # Color header row
    for i, key in enumerate(df.columns):
        cell = table[(0, i)]
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4472C4')
    
    # Make dataset names bold
    for i in range(len(df)):
        cell = table[(i+1, 0)]
        cell.set_text_props(weight='bold')
    
    # Add alternating row colors
    for i in range(len(df)):
        for j in range(len(df.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#E9EDF4')
    
    # Add a title above the table
    plt.figtext(0.5, 0.95, 'Table 2: Accuracy Progression at Key Training Stages', 
                ha='center', fontsize=14, fontweight='bold')
    plt.figtext(0.5, 0.91, 'Audio = Audio/Spectrogram dataset, Camera = Camera Trap Animal ID dataset', 
                ha='center', fontsize=10, fontstyle='italic')
    
    # Save the figure
    plt.savefig('table2_accuracy_progression.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Table 2 (Accuracy Progression) saved as 'table2_accuracy_progression.png'"

# Table 3: Loss Reduction
def create_loss_table():
    # Data
    rounds = ['Initial', '1', '5', '10', '15', '20', '25', '30']
    
    data = {
        'Round': rounds,
        'Audio/Spectrogram (Dist.)': ['-', '2.78', '0.98', '0.33', '0.17', '0.15', '-', '-'],
        'Audio/Spectrogram (Cent.)': ['3.69', '2.82', '1.28', '0.62', '0.42', '0.40', '-', '-'],
        'Camera Trap (Dist.)': ['-', '3.00', '1.18', '0.57', '0.21', '0.20', '0.09', '0.18'],
        'Camera Trap (Cent.)': ['5.68', '3.38', '2.00', '1.74', '1.47', '1.52', '1.33', '1.52']
    }
    
    df = pd.DataFrame(data)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    
    # Color header row
    for i, key in enumerate(df.columns):
        cell = table[(0, i)]
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4472C4')
    
    # Make round numbers bold
    for i in range(len(df)):
        cell = table[(i+1, 0)]
        cell.set_text_props(weight='bold')
    
    # Add alternating row colors
    for i in range(len(df)):
        for j in range(len(df.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#E9EDF4')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('table3_loss_reduction.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Table 3 (Loss Reduction) saved as 'table3_loss_reduction.png'"

# Table 4: Performance Gap
def create_performance_gap_table():
    # Data
    rounds = [5, 10, 15, 20, 25, 30]
    
    data = {
        'Round': rounds,
        'Audio/Spectrogram Accuracy Gap': ['+6.16%', '+8.05%', '+7.25%', '+7.31%', '-', '-'],
        'Camera Trap Accuracy Gap': ['+12.31%', '+21.38%', '+24.81%', '+23.81%', '+24.56%', '+23.90%']
    }
    
    df = pd.DataFrame(data)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    
    # Color header row
    for i, key in enumerate(df.columns):
        cell = table[(0, i)]
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4472C4')
    
    # Make round numbers bold
    for i in range(len(df)):
        cell = table[(i+1, 0)]
        cell.set_text_props(weight='bold')
    
    # Add alternating row colors
    for i in range(len(df)):
        for j in range(len(df.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#E9EDF4')
            
            # Highlight positive gaps
            if j > 0 and '+' in df.iloc[i, j]:
                cell.set_text_props(color='green', weight='bold')
    
    # Save the figure
    plt.tight_layout()
    plt.savefig('table4_performance_gap.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Table 4 (Performance Gap) saved as 'table4_performance_gap.png'"

# Table 3 with an alternative approach
def create_loss_table_alternative():
    # Data with shorter column names
    rounds = ['Initial', '1', '5', '10', '15', '20', '25', '30']
    
    data = {
        'Round': rounds,
        'Audio (Dist.)': ['-', '2.78', '0.98', '0.33', '0.17', '0.15', '-', '-'],
        'Audio (Cent.)': ['3.69', '2.82', '1.28', '0.62', '0.42', '0.40', '-', '-'],
        'Camera (Dist.)': ['-', '3.00', '1.18', '0.57', '0.21', '0.20', '0.09', '0.18'],
        'Camera (Cent.)': ['5.68', '3.38', '2.00', '1.74', '1.47', '1.52', '1.33', '1.52']
    }
    
    df = pd.DataFrame(data)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(12, 6))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    
    # Color header row
    for i, key in enumerate(df.columns):
        cell = table[(0, i)]
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4472C4')
    
    # Make round numbers bold
    for i in range(len(df)):
        cell = table[(i+1, 0)]
        cell.set_text_props(weight='bold')
    
    # Add alternating row colors
    for i in range(len(df)):
        for j in range(len(df.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#E9EDF4')
    
    # Add a title above the table
    plt.figtext(0.5, 0.95, 'Table 3: Loss Reduction Over Training', 
                ha='center', fontsize=14, fontweight='bold')
    plt.figtext(0.5, 0.91, 'Audio = Audio/Spectrogram dataset, Camera = Camera Trap Animal ID dataset', 
                ha='center', fontsize=10, fontstyle='italic')
    
    # Save the figure
    plt.savefig('table3_loss_reduction_alt.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Alternative Table 3 (Loss Reduction) saved as 'table3_loss_reduction_alt.png'"

# Table 4 with alternative approach
def create_performance_gap_table_alternative():
    # Data with shorter column names
    rounds = [5, 10, 15, 20, 25, 30]
    
    data = {
        'Round': rounds,
        'Audio Gap': ['+6.16%', '+8.05%', '+7.25%', '+7.31%', '-', '-'],
        'Camera Gap': ['+12.31%', '+21.38%', '+24.81%', '+23.81%', '+24.56%', '+23.90%']
    }
    
    df = pd.DataFrame(data)
    
    # Create figure and axis
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.axis('off')
    
    # Create table
    table = ax.table(
        cellText=df.values,
        colLabels=df.columns,
        cellLoc='center',
        loc='center',
        bbox=[0, 0, 1, 1]
    )
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1, 1.5)
    
    # Color header row
    for i, key in enumerate(df.columns):
        cell = table[(0, i)]
        cell.set_text_props(weight='bold', color='white')
        cell.set_facecolor('#4472C4')
    
    # Make round numbers bold
    for i in range(len(df)):
        cell = table[(i+1, 0)]
        cell.set_text_props(weight='bold')
    
    # Add alternating row colors
    for i in range(len(df)):
        for j in range(len(df.columns)):
            cell = table[(i+1, j)]
            if i % 2 == 0:
                cell.set_facecolor('#D9E1F2')
            else:
                cell.set_facecolor('#E9EDF4')
            
            # Highlight positive gaps
            if j > 0 and '+' in df.iloc[i, j]:
                cell.set_text_props(color='green', weight='bold')
    
    # Add a title above the table
    plt.figtext(0.5, 0.95, 'Table 4: Distributed vs. Centralized Performance Gap', 
                ha='center', fontsize=14, fontweight='bold')
    plt.figtext(0.5, 0.91, 'Audio = Audio/Spectrogram dataset, Camera = Camera Trap Animal ID dataset', 
                ha='center', fontsize=10, fontstyle='italic')
    
    # Save the figure
    plt.savefig('table4_performance_gap_alt.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Alternative Table 4 (Performance Gap) saved as 'table4_performance_gap_alt.png'"

# Bonus: Create visualization of the accuracy progress over rounds
def create_accuracy_plot():
    # Data
    audio_rounds = list(range(1, 21))
    camera_rounds = list(range(1, 31))
    
    audio_dist_acc = [22.22, 42.59, 55.25, 62.96, 69.86, 72.74, 82.10, 80.45, 85.49, 89.61, 
                     90.84, 93.21, 93.00, 92.59, 93.83, 92.90, 94.86, 95.68, 95.68, 94.96]
    audio_cent_acc = [4.12, 20.25, 40.25, 48.97, 55.64, 63.70, 66.75, 71.19, 74.40, 77.61, 
                     81.56, 84.03, 85.10, 86.58, 86.09, 86.58, 86.26, 87.57, 87.33, 87.65]
    
    camera_dist_acc = [28.56, 44.78, 55.22, 62.62, 67.35, 73.12, 67.85, 76.16, 76.02, 83.42,
                      90.19, 87.74, 90.37, 91.01, 93.32, 92.87, 94.50, 94.14, 94.32, 92.46,
                      95.00, 96.23, 96.41, 95.00, 97.00, 95.00, 96.82, 96.73, 97.32, 93.82]
    camera_cent_acc = [0.87, 23.76, 38.17, 46.23, 51.28, 55.04, 58.50, 55.04, 59.44, 58.61,
                      62.04, 67.24, 67.24, 68.47, 68.15, 68.51, 69.66, 70.31, 68.73, 69.95,
                      68.65, 70.60, 71.11, 71.65, 71.65, 72.44, 70.31, 71.72, 71.69, 69.92]
    
    # Create plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
    
    # Audio dataset
    ax1.plot(audio_rounds, audio_dist_acc, 'o-', color='#4472C4', linewidth=2, label='Distributed')
    ax1.plot(audio_rounds, audio_cent_acc, 's-', color='#ED7D31', linewidth=2, label='Centralized')
    ax1.set_title('Audio/Spectrogram Dataset', fontweight='bold')
    ax1.set_xlabel('Training Round')
    ax1.set_ylabel('Accuracy (%)')
    ax1.set_ylim(0, 100)
    ax1.grid(True, linestyle='--', alpha=0.7)
    ax1.legend()
    
    # Camera trap dataset
    ax2.plot(camera_rounds, camera_dist_acc, 'o-', color='#4472C4', linewidth=2, label='Distributed')
    ax2.plot(camera_rounds, camera_cent_acc, 's-', color='#ED7D31', linewidth=2, label='Centralized')
    ax2.set_title('Camera Trap Animal ID Dataset', fontweight='bold')
    ax2.set_xlabel('Training Round')
    ax2.set_ylabel('Accuracy (%)')
    ax2.set_ylim(0, 100)
    ax2.grid(True, linestyle='--', alpha=0.7)
    ax2.legend()
    
    plt.tight_layout()
    plt.savefig('accuracy_progress_plot.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    return "Accuracy Progress Plot saved as 'accuracy_progress_plot.png'"

# Execute all functions to generate all tables and plots
print(create_summary_table())
print(create_accuracy_progression_table())
print(create_loss_table())
print(create_performance_gap_table())
print(create_accuracy_plot())

# Create alternative versions with shorter names
print(create_loss_table_alternative())
print(create_performance_gap_table_alternative())