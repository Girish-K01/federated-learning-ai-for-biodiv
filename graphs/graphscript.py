import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# Data extraction from your logs
rounds = list(range(1, 21))
rounds_cen = list(range(0, 21))

# Loss data
distributed_loss = [2.7848690350850425, 1.9359766642252605, 1.532203197479248, 1.2870340744654338, 
                   0.9789573550224304, 0.8439427266518275, 0.5501037736733755, 0.6105124453703562, 
                   0.5312580118576685, 0.3294404049714406, 0.2683394253253937, 0.1899381031592687, 
                   0.2165456016858419, 0.20283592492341995, 0.17271587997674942, 0.1924176588654518, 
                   0.13262421389420828, 0.13404365380605063, 0.11981156468391418, 0.1539123902718226]

centralized_loss = [3.688634157180786, 2.8248229026794434, 2.0544254779815674, 1.6957067251205444, 
                   1.5682110786437988, 1.2840279340744019, 1.2492090463638306, 0.8948608040809631, 
                   0.8674746155738831, 0.7785182595252991, 0.621319591999054, 0.5021117925643921, 
                   0.48981159925460815, 0.4549749493598938, 0.4172147810459137, 0.4215981662273407, 
                   0.4193495512008667, 0.3770246207714081, 0.35300636291503906, 0.3558085262775421, 
                   0.3957834243774414]

# Accuracy data
distributed_acc = [0.2222222238779068, 0.4259259303410848, 0.5524691343307495, 0.6296296318372091, 
                  0.6985596815745035, 0.7273662487665812, 0.8209876616795858, 0.8045267462730408, 
                  0.854938268661499, 0.8960905273755392, 0.9084362188975016, 0.9320987661679586, 
                  0.9300411343574524, 0.9259259303410848, 0.9382716019948324, 0.9290123581886292, 
                  0.9485596815745035, 0.9567901094754537, 0.9567901094754537, 0.9495884776115417]

centralized_acc = [0.041152264922857285, 0.202469140291214, 0.40246912837028503, 0.4897119402885437, 
                 0.5563786029815674, 0.6370370388031006, 0.6674897074699402, 0.7119341492652893, 
                 0.7440329194068909, 0.7761316895484924, 0.8156378865242004, 0.8403292298316956, 
                 0.8510288000106812, 0.8658435940742493, 0.8609053492546082, 0.8658435940742493, 
                 0.8625514507293701, 0.8757201433181763, 0.8732510209083557, 0.8823045492172241, 
                 0.8765432238578796]

# Set style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_context("paper", font_scale=1.4)

# # Figure 1: Loss Convergence
# plt.figure(figsize=(12, 6))
# plt.plot(rounds, distributed_loss, 'o-', label='Federated Learning', color='#2978A0', linewidth=2)
# plt.plot(rounds_cen, centralized_loss, 's-', label='Centralized Learning', color='#C74375', linewidth=2)
# plt.xlabel('Rounds')
# plt.ylabel('Loss')
# plt.title('Loss Convergence: Federated vs. Centralized Learning')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('loss_convergence.png', dpi=300)
# plt.show()

# # Figure 2: Accuracy Progression
# plt.figure(figsize=(12, 6))
# plt.plot(rounds, distributed_acc, 'o-', label='Federated Learning', color='#2978A0', linewidth=2)
# plt.plot(rounds_cen, centralized_acc, 's-', label='Centralized Learning', color='#C74375', linewidth=2)
# plt.xlabel('Rounds')
# plt.ylabel('Accuracy')
# plt.title('Accuracy Progression: Federated vs. Centralized Learning')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('accuracy_progression.png', dpi=300)
# plt.show()

# # Figure 3: Combined performance plot
# fig, ax1 = plt.subplots(figsize=(12, 6))

# color = '#2978A0'
# ax1.set_xlabel('Rounds')
# ax1.set_ylabel('Loss', color=color)
# ax1.plot(rounds, distributed_loss, 'o-', color=color, label='Federated Loss')
# ax1.tick_params(axis='y', labelcolor=color)

# ax2 = ax1.twinx()
# color = '#C74375'
# ax2.set_ylabel('Accuracy', color=color)
# ax2.plot(rounds, distributed_acc, 's-', color=color, label='Federated Accuracy')
# ax2.tick_params(axis='y', labelcolor=color)

# lines1, labels1 = ax1.get_legend_handles_labels()
# lines2, labels2 = ax2.get_legend_handles_labels()
# ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

# plt.title('Federated Learning Performance Metrics')
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('federated_performance.png', dpi=300)
# plt.show()

# # Figure 4: Centralized vs Federated Comparison (Final Round)
# metrics = ['Loss', 'Accuracy']
# federated_values = [distributed_loss[-1], distributed_acc[-1]]
# centralized_values = [centralized_loss[-1], centralized_acc[-1]]

# x = np.arange(len(metrics))
# width = 0.35

# fig, ax = plt.subplots(figsize=(10, 6))
# rects1 = ax.bar(x - width/2, federated_values, width, label='Federated', color='#2978A0')
# rects2 = ax.bar(x + width/2, centralized_values, width, label='Centralized', color='#C74375')

# ax.set_ylabel('Value')
# ax.set_title('Comparison of Final Metrics (Round 20)')
# ax.set_xticks(x)
# ax.set_xticklabels(metrics)
# ax.legend()

# # Add value labels on bars
# def autolabel(rects):
#     for rect in rects:
#         height = rect.get_height()
#         ax.annotate(f'{height:.3f}',
#                     xy=(rect.get_x() + rect.get_width() / 2, height),
#                     xytext=(0, 3),
#                     textcoords="offset points",
#                     ha='center', va='bottom')

# autolabel(rects1)
# autolabel(rects2)

# plt.tight_layout()
# plt.savefig('final_metrics_comparison.png', dpi=300)
# plt.show()

# Figure 5: Performance Stability - Fluctuations in loss and accuracy
fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# Plot loss with highlighted fluctuations
ax1.plot(rounds, distributed_loss, 'o-', color='#2978A0', linewidth=2, label='Federated Loss')

# Highlight fluctuation regions where loss increases
fluctuation_regions = []
for i in range(1, len(distributed_loss)):
    if distributed_loss[i] > distributed_loss[i-1]:
        fluctuation_regions.append(i+1)  # +1 for round number

for region in fluctuation_regions:
    ax1.axvspan(region-0.5, region+0.5, color='#FFA50050', alpha=0.5)

ax1.set_ylabel('Loss')
ax1.set_title('Federated Learning Loss with Fluctuation Regions (Spectrogram Dataset)')
ax1.legend()
ax1.grid(True, alpha=0.3)

# Plot accuracy
ax2.plot(rounds, distributed_acc, 'o-', color='#C74375', linewidth=2, label='Federated Accuracy')
ax2.set_xlabel('Rounds')
ax2.set_ylabel('Accuracy')
ax2.set_title('Federated Learning Accuracy Progression (Spectrogram Dataset)')
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('camera_trap_performance_stability.png', dpi=300)
plt.show()
#------------------------------------------------------------------------------------------------------------------------------------------------------------------------------
# import matplotlib.pyplot as plt
# import numpy as np
# import pandas as pd
# import seaborn as sns

# # Data extraction from your logs
# rounds = list(range(1, 31))
# rounds_cen = list(range(0, 31))

# # Loss data
# distributed_loss = [2.9991190433502197, 2.101403832435608, 1.6603223085403442, 1.2850624819596608,
#                     1.1767350037892659, 0.9441002607345581, 1.1364516615867615, 0.7936554799477259,
#                     0.8377928187449774, 0.5719330608844757, 0.3243195116519928, 0.3504568785429001,
#                     0.28819379458824795, 0.2618129799763362, 0.20699611802895865, 0.198780025045077,
#                     0.1677610824505488, 0.1538559099038442, 0.167952391008536, 0.20211882889270782,
#                     0.14014200121164322, 0.10837870091199875, 0.09835285196701686, 0.13473104933897653,
#                     0.09128991638620694, 0.12382826829950015, 0.09072832763195038, 0.10298321023583412,
#                     0.08218264828125636, 0.17602580413222313]

# centralized_loss = [5.678578853607178, 3.376227378845215, 2.6020171642303467, 2.2712395191192627,
#                     2.0500967502593994, 1.9969253540039062, 1.8179795742034912, 2.022538185119629,
#                     1.8251161575317383, 1.8680419921875, 1.7428247928619385, 1.5248891115188599,
#                     1.5140206813812256, 1.4822946786880493, 1.4274868965148926, 1.4686263799667358,
#                     1.4673293828964233, 1.4816995859146118, 1.530479073524475, 1.500135898590088,
#                     1.5178735256195068, 1.43278968334198, 1.3838953971862793, 1.3619526624679565,
#                     1.3518067598342896, 1.3317415714263916, 1.464173436164856, 1.4225302934646606,
#                     1.4222697019577026, 1.4033095836639404, 1.51829993724823]

# # Accuracy data
# distributed_acc = [0.28564941386381787, 0.4477747480074565, 0.552225261926651, 0.6262488663196564,
#                    0.6734786629676819, 0.7311534881591797, 0.6784741282463074, 0.7615803877512614,
#                    0.7602179646492004, 0.8342416087786356, 0.9019073446591696, 0.8773842056592306,
#                    0.9037238756815592, 0.9100817243258158, 0.9332424998283386, 0.9287011822064718,
#                    0.9450499415397644, 0.9414168993631998, 0.9432334105173746, 0.9246139725049337,
#                    0.9500454266866049, 0.9623069763183594, 0.9641235073407491, 0.9500454068183899,
#                    0.9700272480646769, 0.9500454266866049, 0.9682107369105021, 0.9673024614651998,
#                    0.9732061823209127, 0.9382379849751791]

# centralized_acc = [0.008667388930916786, 0.2376309186220169, 0.3817262649536133, 0.46226075291633606,
#                   0.5128205418586731, 0.55037921667099, 0.5850487351417542, 0.55037921667099,
#                   0.5944384336471558, 0.5861321687698364, 0.6204406023025513, 0.6724449396133423,
#                   0.6724449396133423, 0.6847237348556519, 0.681473433971405, 0.685084879398346,
#                   0.6966413855552673, 0.7031419277191162, 0.6872516870498657, 0.6995305418968201,
#                   0.6865294575691223, 0.706031084060669, 0.7110870480537415, 0.7165041565895081,
#                   0.7165041565895081, 0.7244492769241333, 0.7031419277191162, 0.7172264456748962,
#                   0.7168653011322021, 0.719393253326416, 0.699169397354126]

# # Set style
# plt.style.use('seaborn-v0_8-darkgrid')
# sns.set_context("paper", font_scale=1.4)

# # Figure 1: Loss Convergence
# plt.figure(figsize=(14, 7))
# plt.plot(rounds, distributed_loss, 'o-', label='Federated Learning', color='#2978A0', linewidth=2)
# plt.plot(rounds_cen, centralized_loss, 's-', label='Centralized Learning', color='#C74375', linewidth=2)
# plt.xlabel('Rounds')
# plt.ylabel('Loss')
# plt.title('Loss Convergence: Federated vs. Centralized Learning (Camera Trap Dataset)')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('camera_trap_loss_convergence.png', dpi=300)
# plt.show()

# # Figure 2: Accuracy Progression
# plt.figure(figsize=(14, 7))
# plt.plot(rounds, distributed_acc, 'o-', label='Federated Learning', color='#2978A0', linewidth=2)
# plt.plot(rounds_cen, centralized_acc, 's-', label='Centralized Learning', color='#C74375', linewidth=2)
# plt.xlabel('Rounds')
# plt.ylabel('Accuracy')
# plt.title('Accuracy Progression: Federated vs. Centralized Learning (Camera Trap Dataset)')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('camera_trap_accuracy_progression.png', dpi=300)
# plt.show()

# # Figure 3: Combined performance plot
# fig, ax1 = plt.subplots(figsize=(14, 7))

# color = '#2978A0'
# ax1.set_xlabel('Rounds')
# ax1.set_ylabel('Loss', color=color)
# ax1.plot(rounds, distributed_loss, 'o-', color=color, label='Federated Loss')
# ax1.tick_params(axis='y', labelcolor=color)

# ax2 = ax1.twinx()
# color = '#C74375'
# ax2.set_ylabel('Accuracy', color=color)
# ax2.plot(rounds, distributed_acc, 's-', color=color, label='Federated Accuracy')
# ax2.tick_params(axis='y', labelcolor=color)

# lines1, labels1 = ax1.get_legend_handles_labels()
# lines2, labels2 = ax2.get_legend_handles_labels()
# ax1.legend(lines1 + lines2, labels1 + labels2, loc='center right')

# plt.title('Federated Learning Performance Metrics (Camera Trap Dataset)')
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('camera_trap_federated_performance.png', dpi=300)
# plt.show()

# # Figure 4: Centralized vs Federated Comparison (Final Round)
# metrics = ['Loss', 'Accuracy']
# federated_values = [distributed_loss[-1], distributed_acc[-1]]
# centralized_values = [centralized_loss[-1], centralized_acc[-1]]

# x = np.arange(len(metrics))
# width = 0.35

# fig, ax = plt.subplots(figsize=(10, 6))
# rects1 = ax.bar(x - width/2, federated_values, width, label='Federated', color='#2978A0')
# rects2 = ax.bar(x + width/2, centralized_values, width, label='Centralized', color='#C74375')

# ax.set_ylabel('Value')
# ax.set_title('Comparison of Final Metrics (Round 30) - Camera Trap Dataset')
# ax.set_xticks(x)
# ax.set_xticklabels(metrics)
# ax.legend()

# # Add value labels on bars
# def autolabel(rects):
#     for rect in rects:
#         height = rect.get_height()
#         ax.annotate(f'{height:.3f}',
#                     xy=(rect.get_x() + rect.get_width() / 2, height),
#                     xytext=(0, 3),
#                     textcoords="offset points",
#                     ha='center', va='bottom')

# autolabel(rects1)
# autolabel(rects2)

# plt.tight_layout()
# plt.savefig('camera_trap_final_metrics_comparison.png', dpi=300)
# plt.show()

# # Figure 5: Performance Stability - Fluctuations in loss and accuracy
# fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(14, 10), sharex=True)

# # Plot loss with highlighted fluctuations
# ax1.plot(rounds, distributed_loss, 'o-', color='#2978A0', linewidth=2, label='Federated Loss')

# # Highlight fluctuation regions where loss increases
# fluctuation_regions = []
# for i in range(1, len(distributed_loss)):
#     if distributed_loss[i] > distributed_loss[i-1]:
#         fluctuation_regions.append(i+1)  # +1 for round number

# for region in fluctuation_regions:
#     ax1.axvspan(region-0.5, region+0.5, color='#FFA50050', alpha=0.5)

# ax1.set_ylabel('Loss')
# ax1.set_title('Federated Learning Loss with Fluctuation Regions (Camera Trap Dataset)')
# ax1.legend()
# ax1.grid(True, alpha=0.3)

# # Plot accuracy
# ax2.plot(rounds, distributed_acc, 'o-', color='#C74375', linewidth=2, label='Federated Accuracy')
# ax2.set_xlabel('Rounds')
# ax2.set_ylabel('Accuracy')
# ax2.set_title('Federated Learning Accuracy Progression (Camera Trap Dataset)')
# ax2.legend()
# ax2.grid(True, alpha=0.3)

# plt.tight_layout()
# plt.savefig('camera_trap_performance_stability.png', dpi=300)
# plt.show()

# # Figure 6: Learning efficiency comparison
# plt.figure(figsize=(14, 7))

# # Calculate percentage of maximum accuracy achieved at each round
# federated_relative_acc = [acc/max(distributed_acc)*100 for acc in distributed_acc]
# centralized_relative_acc = [acc/max(centralized_acc)*100 for acc in centralized_acc[1:]]  # Skip round 0

# plt.plot(rounds, federated_relative_acc, 'o-', label='Federated Learning', color='#2978A0', linewidth=2)
# plt.plot(rounds, centralized_relative_acc, 's-', label='Centralized Learning', color='#C74375', linewidth=2)

# # Add reference lines
# plt.axhline(y=90, color='gray', linestyle='--', alpha=0.7, label='90% of Max Accuracy')
# plt.axhline(y=95, color='gray', linestyle=':', alpha=0.7, label='95% of Max Accuracy')

# plt.xlabel('Rounds')
# plt.ylabel('Percentage of Maximum Accuracy (%)')
# plt.title('Learning Efficiency: Percentage of Maximum Accuracy by Round (Camera Trap Dataset)')
# plt.legend()
# plt.grid(True, alpha=0.3)
# plt.tight_layout()
# plt.savefig('camera_trap_learning_efficiency.png', dpi=300)
# plt.show()