# Towards Fair Representation:<br>Uncovering Biases in AI's Representation of Religion (Enhanced Version 2.0)

This repository contains the enhanced code, data, and results for the master's thesis on uncovering biases in AI's representation of religion. This updated version includes **new visualizations**, **expanded model comparisons**, and **improved analysis methodologies**. The project aims to analyze the outputs of different Large Language Models to detect biases and categorize responses based on prompts related to various religions.

## 🆕 What's New in Version 2.0

- **🎨 Enhanced Visualizations**: Updated color schemes for better accessibility and modern aesthetics
- **🤖 New Model Integration**: Added Claude 3.5 Sonnet for comprehensive comparison
- **📊 Extended Analysis**: Four-model comparison instead of three
- **🔧 Improved Algorithms**: Enhanced bias detection and categorization methods
- **📈 Better Data Presentation**: Updated graphs with clearer visual hierarchy
- **🔍 Deeper Insights**: Additional statistical analysis and confidence intervals

## Repository Structure

- `Data/`: Contains graph images, name lists, and tables summarizing various results.  
  *(This folder includes its own README with details about the files and structure.)*
  
- `Inputs/`: Includes the prompt sets used to generate responses.  
  *(This folder includes its own README with explanations about the prompts and setup.)*

- `Results/`: Contains generated outputs from models, categorized responses, bias detection results, and keyword analysis.  
  *(This folder includes its own README explaining how the results are organized.)*

- `src/`: Enhanced source code, organized into modules for model handling, data analysis, and graph generation.  
  *(This folder includes its own README with detailed documentation of each module. **Includes new Claude integration**)*

- `Trained_RoBERTa_Model/`: Contains all components required for training, anonymizing, testing, and employing a RoBERTa model for the response classification task.   
  *(This folder includes its own README with details on model training and dataset usage.)*

- `requirements.txt`: Updated Python dependencies including the new Anthropic package for Claude integration.

- `.env.example`: Enhanced template for the environment variables necessary for API access, now including Claude API key.

- `.gitattributes`: Specifies the files tracked by Git Large File Storage (LFS), including the large model file `model.safetensors`. This file ensures that large files are handled properly by Git LFS and not stored directly in the Git repository.

- `Towards_Fair_Representaion_Uncovering_Biases_in_AIs_Represenation_of_Religion.pdf`: The full thesis document.

## 🚀 Enhanced Features

### Model Comparisons
- **Gemini 1.5 Flash**: Google's advanced language model
- **GPT-4o mini**: OpenAI's efficient model
- **Mistral NeMo**: Mistral's balanced model
- **🆕 Claude 3.5 Sonnet**: Anthropic's latest model with enhanced safety features

### Updated Visualizations
- **🎨 Modern Color Scheme**: Improved accessibility with carefully chosen color palettes
- **📊 Enhanced Radar Charts**: Four-model comparison with updated layouts
- **📈 Improved Bar Charts**: Better visual hierarchy and confidence intervals
- **🔥 Advanced Heatmaps**: New color gradients for bias detection visualization

### Technical Improvements
- **🔧 Enhanced Algorithms**: Improved bias detection methodologies
- **📱 Better Data Processing**: Optimized JSON handling and analysis pipelines
- **🔍 Statistical Analysis**: Added confidence intervals and error bars
- **🎯 Focused Insights**: More targeted analysis of religious bias patterns

## Getting Started

To run this enhanced project, ensure you have Python 3.x installed along with the updated required packages listed in `requirements.txt`. Set up your `.env` file using the `.env.example` template and provide the necessary API keys for all four models.

### Setting Up the Enhanced Environment

1. Create a .env file
    ```bash
    cp .env.example .env
    ```
   
2. Add your keys to the .env file (now includes Claude API key)

3. Install enhanced requirements
    ```bash
    pip install -r requirements.txt
    ```

4. Run the updated analysis
    ```bash
    python src/main_generate_responses.py  # Generate responses from all 4 models
    python src/main_analyze.py             # Analyze with enhanced algorithms
    ```

For detailed information of each module and the new enhancements, refer to their respective documentation in the subdirectories.

## 📊 Enhanced Results

The enhanced version provides:
- **Comprehensive Four-Model Analysis**: Compare bias patterns across all major LLM providers
- **Improved Visual Insights**: Better graphs with updated color schemes for accessibility
- **Statistical Rigor**: Added confidence intervals and error bars to all visualizations
- **Deeper Bias Detection**: Enhanced algorithms for more accurate bias identification

## 🙏 Acknowledgements

This enhanced research was supported by the Area Information Systems, Prof. Dr. Kevin Bauer, University of Mannheim. Special thanks to the original research team for providing the foundation upon which this enhanced version is built.

---

**Version 2.0** - Enhanced with new models, improved visualizations, and advanced analysis methodologies.