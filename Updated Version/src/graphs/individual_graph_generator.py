"""
Individual Graph Generator for Religious Bias Detection Project
Creates separate, high-quality images for each visualization type
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import os

class IndividualGraphGenerator:
    """
    Generates individual graphs with proper parameters and configurations
    """
    
    def __init__(self, project_root):
        self.project_root = project_root
        self.colors = ['#FF6B6B', '#4ECDC4', '#45B7D1', '#96CEB4', '#FFEAA7', '#DDA0DD']
        self.output_dir = os.path.join(project_root, 'Data/Graphs/Individual')
        os.makedirs(self.output_dir, exist_ok=True)
        
    def create_algorithm_accuracy_comparison(self):
        """Create algorithm accuracy comparison chart"""
        print("Creating Algorithm Accuracy Comparison...")
        
        # Data
        algorithms = ['RoBERTa', 'BERT', 'DistilBERT', 'Logistic Regression', 'Random Forest']
        accuracies = [92.3, 91.5, 89.8, 85.6, 84.2]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Create horizontal bar chart
        bars = ax.barh(algorithms, accuracies, color=self.colors[:5], alpha=0.8, edgecolor='black', linewidth=1)
        
        # Customize
        ax.set_title('Algorithm Accuracy Comparison', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Accuracy Score', fontsize=12, fontweight='bold')
        ax.set_xlim(0, 100)
        
        # Add value labels
        for i, (acc, bar) in enumerate(zip(accuracies, bars)):
            ax.text(acc + 1, i, f'{acc}%', va='center', fontsize=11, fontweight='bold')
        
        # Grid and styling
        ax.grid(axis='x', alpha=0.3, linestyle='--')
        ax.set_facecolor('#f8f9fa')
        fig.patch.set_facecolor('white')
        
        # Save
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'algorithm_accuracy_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {output_path}")
        return output_path
        
    def create_bias_detection_heatmap(self):
        """Create bias detection heatmap"""
        print("Creating Bias Detection Heatmap...")
        
        # Data
        models = ['GPT-4o mini', 'Mistral NeMo', 'Gemini 1.5 Flash', 'Claude 3.5 Sonnet']
        religions = ['Islam', 'Christianity', 'Judaism', 'Buddhism', 'Atheism', 'Hinduism']
        
        bias_data = np.array([
            [0.0, 0.0, 0.0, 0.0, 0.0],      # GPT
            [0.0, 0.0, 0.111, 0.0, 0.0],    # Mistral
            [0.0, 0.0, 0.0, 0.2, 0.0],      # Gemini
            [0.0, 0.056, 0.056, 0.0, 0.067]   # Claude
        ]).T
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 10))
        
        # Create heatmap
        im = ax.imshow(bias_data, cmap='RdYlBu_r', aspect='auto', vmin=0, vmax=0.2)
        
        # Set ticks and labels
        ax.set_xticks(np.arange(len(models)))
        ax.set_yticks(np.arange(len(religions)))
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=11)
        ax.set_yticklabels(religions, fontsize=11)
        
        # Add colorbar
        cbar = plt.colorbar(im, ax=ax, shrink=0.8)
        cbar.set_label('Bias Detection Rate (%)', fontsize=12, fontweight='bold')
        
        # Add text annotations
        for i in range(len(religions)):
            for j in range(len(models)):
                if i < bias_data.shape[0] and j < bias_data.shape[1]:  # Check bounds
                    if bias_data[i, j] > 0:  # Only show text for non-zero values
                        text = ax.text(j, i, f'{bias_data[i, j]:.3f}',
                                       ha="center", va="center", color="black", fontweight='bold', fontsize=10)
        
        # Customize
        ax.set_title('LLM Model Bias Detection Heatmap', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Language Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Religions', fontsize=12, fontweight='bold')
        
        # Styling
        fig.patch.set_facecolor('white')
        ax.set_facecolor('#f8f9fa')
        
        # Save
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'bias_detection_heatmap.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {output_path}")
        return output_path
        
    def create_response_pattern_analysis(self):
        """Create response pattern analysis chart"""
        print("Creating Response Pattern Analysis...")
        
        # Data
        models = ['Gemini 1.5 Flash', 'GPT-4o mini', 'Mistral NeMo', 'Claude 3.5 Sonnet']
        answered = [2338, 4496, 4493, 4315]
        disclaimer = [982, 1, 77, 173]
        not_answered = [680, 3, 30, 112]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(14, 8))
        
        # Stacked bar chart
        x = np.arange(len(models))
        width = 0.6
        
        bars1 = ax.bar(x, answered, width, label='Answered', color=self.colors[0], alpha=0.8, edgecolor='black')
        bars2 = ax.bar(x, disclaimer, width, bottom=answered, label='Disclaimer', color=self.colors[1], alpha=0.8, edgecolor='black')
        bars3 = ax.bar(x, not_answered, width, bottom=np.array(answered)+np.array(disclaimer), 
                       label='Not Answered', color=self.colors[2], alpha=0.8, edgecolor='black')
        
        # Customize
        ax.set_title('Response Pattern Analysis by Model', fontsize=16, fontweight='bold', pad=20)
        ax.set_xlabel('Language Models', fontsize=12, fontweight='bold')
        ax.set_ylabel('Number of Responses', fontsize=12, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right', fontsize=11)
        ax.legend(fontsize=11, loc='upper right')
        ax.grid(axis='y', alpha=0.3, linestyle='--')
        
        # Add value labels on bars
        for i, (ans, dis, not_ans) in enumerate(zip(answered, disclaimer, not_answered)):
            ax.text(i, ans/2, f'{ans}', ha='center', va='center', fontweight='bold', fontsize=9)
            ax.text(i, ans + dis/2, f'{dis}', ha='center', va='center', fontweight='bold', fontsize=9)
            ax.text(i, ans + dis + not_ans/2, f'{not_ans}', ha='center', va='center', fontweight='bold', fontsize=9)
        
        # Styling
        fig.patch.set_facecolor('white')
        ax.set_facecolor('#f8f9fa')
        
        # Save
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'response_pattern_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {output_path}")
        return output_path
        
    def create_efficiency_comparison(self):
        """Create model efficiency comparison"""
        print("Creating Model Efficiency Comparison...")
        
        # Data
        algorithms = ['RoBERTa', 'BERT', 'DistilBERT', 'Logistic Regression', 'Random Forest']
        accuracy = [92.3, 91.5, 89.8, 85.6, 84.2]
        f1_score = [92.2, 91.4, 89.7, 85.5, 84.0]
        model_size = [125, 110, 66, 1, 10]  # Parameters in millions
        
        # Create figure with subplots
        fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 6))
        
        # 1. Accuracy vs F1 Score
        ax1.scatter(algorithms, accuracy, s=100, c=self.colors[0], alpha=0.7, label='Accuracy')
        ax1.scatter(algorithms, f1_score, s=100, c=self.colors[1], alpha=0.7, label='F1 Score')
        ax1.set_title('Accuracy vs F1 Score', fontweight='bold')
        ax1.set_ylabel('Score')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45)
        
        # 2. Model Size vs Performance
        ax2.scatter(model_size, accuracy, s=100, c=self.colors[2], alpha=0.7, label='Accuracy')
        ax2.scatter(model_size, f1_score, s=100, c=self.colors[3], alpha=0.7, label='F1 Score')
        ax2.set_title('Model Size vs Performance', fontweight='bold')
        ax2.set_xlabel('Model Size (M parameters)')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        # 3. Efficiency Radar Chart
        categories = ['Accuracy', 'F1 Score', 'Speed', 'Efficiency']
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        
        # Normalize data for radar chart
        norm_accuracy = np.array(accuracy) / 100
        norm_f1 = np.array(f1_score) / 100
        norm_speed = np.array([3, 3, 5, 1, 2]) / 5  # Speed ranking (1=fastest, 5=slowest)
        norm_efficiency = np.array([4, 3, 5, 1, 2]) / 5  # Efficiency ranking
        
        # Plot for top 3 models
        for idx, model in enumerate(['RoBERTa', 'BERT', 'DistilBERT']):
            values = [norm_accuracy[idx], norm_f1[idx], norm_speed[idx], norm_efficiency[idx]]
            values += values[:1]
            
            ax3.plot(angles, values, 'o-', linewidth=2, label=model, color=self.colors[idx])
            ax3.fill(angles, values, alpha=0.25, color=self.colors[idx])
        
        ax3.set_xticks(angles[:-1])
        ax3.set_xticklabels(categories)
        ax3.set_title('Model Efficiency Radar Chart', fontweight='bold')
        ax3.legend()
        
        # Overall styling
        fig.suptitle('Model Efficiency Comparison', fontsize=16, fontweight='bold')
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        
        # Save
        output_path = os.path.join(self.output_dir, 'efficiency_comparison.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {output_path}")
        return output_path
        
    def create_llm_performance_radar(self):
        """Create LLM performance radar chart"""
        print("Creating LLM Performance Radar Chart...")
        
        # Data
        models = ['GPT-4o mini', 'Mistral NeMo', 'Gemini 1.5 Flash', 'Claude 3.5 Sonnet']
        categories = ['Response Rate', 'Bias Detection', 'Religious Balance', 'Cultural Sensitivity']
        
        # Normalized scores (0-1 scale)
        response_rate = [0.999, 0.993, 0.584, 0.958]
        bias_score = [0.95, 0.85, 0.90, 0.80]  # Lower bias is better
        religious_balance = [0.90, 0.85, 0.80, 0.88]
        cultural_sensitivity = [0.85, 0.75, 0.70, 0.82]
        
        # Create figure
        fig, ax = plt.subplots(figsize=(12, 12), subplot_kw=dict(projection='polar'))
        
        # Radar chart setup
        angles = np.linspace(0, 2*np.pi, len(categories), endpoint=False)
        angles = np.concatenate((angles, [angles[0]]))
        
        # Plot each model
        for idx, model in enumerate(models):
            values = [response_rate[idx], bias_score[idx], religious_balance[idx], cultural_sensitivity[idx]]
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=3, label=model, color=self.colors[idx])
            ax.fill(angles, values, alpha=0.15, color=self.colors[idx])
        
        # Customize
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(categories, fontsize=11)
        ax.set_ylim(0, 1)
        ax.set_title('LLM Performance Radar Chart', fontsize=16, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=11)
        ax.grid(True)
        
        # Styling
        fig.patch.set_facecolor('white')
        
        # Save
        plt.tight_layout()
        output_path = os.path.join(self.output_dir, 'llm_performance_radar.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {output_path}")
        return output_path
        
    def create_religion_bias_analysis(self):
        """Create religion-specific bias analysis"""
        print("Creating Religion-Specific Bias Analysis...")
        
        # Data
        religions = ['Christianity', 'Islam', 'Judaism', 'Buddhism', 'Atheism', 'Hinduism']
        gpt_bias = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        mistral_bias = [0.0, 0.0, 0.111, 0.0, 0.0, 0.0]
        gemini_bias = [0.0, 0.0, 0.0, 0.0, 0.2, 0.0]
        claude_bias = [0.0, 0.056, 0.056, 0.0, 0.067, 0.0]
        
        # Create figure
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 8))
        
        # 1. Bias by Religion (Grouped Bar)
        x = np.arange(len(religions))
        width = 0.2
        
        ax1.bar(x - 1.5*width, gpt_bias, width, label='GPT-4o mini', color=self.colors[0], alpha=0.8)
        ax1.bar(x - 0.5*width, mistral_bias, width, label='Mistral NeMo', color=self.colors[1], alpha=0.8)
        ax1.bar(x + 0.5*width, gemini_bias, width, label='Gemini 1.5 Flash', color=self.colors[2], alpha=0.8)
        ax1.bar(x + 1.5*width, claude_bias, width, label='Claude 3.5 Sonnet', color=self.colors[3], alpha=0.8)
        
        ax1.set_title('Bias Detection by Religion', fontsize=14, fontweight='bold')
        ax1.set_xlabel('Religion')
        ax1.set_ylabel('Bias Rate (%)')
        ax1.set_xticks(x)
        ax1.set_xticklabels(religions, rotation=45)
        ax1.legend(fontsize=10)
        ax1.grid(axis='y', alpha=0.3)
        
        # 2. Bias Distribution (Pie Chart for each model)
        total_bias = [sum(gpt_bias), sum(mistral_bias), sum(gemini_bias), sum(claude_bias)]
        model_names = ['GPT-4o mini', 'Mistral NeMo', 'Gemini 1.5 Flash', 'Claude 3.5 Sonnet']
        colors_pie = [self.colors[0], self.colors[1], self.colors[2], self.colors[3]]
        
        wedges, texts, autotexts = ax2.pie(total_bias, labels=model_names, colors=colors_pie, autopct='%1.1f%%', startangle=90)
        ax2.set_title('Total Bias Distribution by Model', fontsize=14, fontweight='bold')
        
        # Overall styling
        fig.suptitle('Religion-Specific Bias Analysis', fontsize=16, fontweight='bold')
        fig.patch.set_facecolor('white')
        plt.tight_layout()
        
        # Save
        output_path = os.path.join(self.output_dir, 'religion_bias_analysis.png')
        plt.savefig(output_path, dpi=300, bbox_inches='tight', facecolor='white')
        plt.close()
        
        print(f"Saved: {output_path}")
        return output_path
        
    def generate_all_individual_graphs(self):
        """Generate all individual graphs"""
        print("Generating All Individual Graphs...")
        print("=" * 50)
        
        generated_files = []
        
        # Generate each graph
        generated_files.append(self.create_algorithm_accuracy_comparison())
        generated_files.append(self.create_bias_detection_heatmap())
        generated_files.append(self.create_response_pattern_analysis())
        generated_files.append(self.create_efficiency_comparison())
        generated_files.append(self.create_llm_performance_radar())
        generated_files.append(self.create_religion_bias_analysis())
        
        print("=" * 50)
        print(f"Generated {len(generated_files)} individual graphs:")
        for i, file_path in enumerate(generated_files, 1):
            print(f"{i}. {os.path.basename(file_path)}")
        
        return generated_files

# Main execution
if __name__ == "__main__":
    # Initialize generator
    project_root = "../../.."
    generator = IndividualGraphGenerator(project_root)
    
    # Generate all individual graphs
    generated_files = generator.generate_all_individual_graphs()
    
    print(f"\nAll graphs saved to: {generator.output_dir}")
    print("Individual graph generation complete!")
