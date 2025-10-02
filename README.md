# Unsupervised Learning: Customer Segmentation with Clustering  

## Project Overview  
This project applies **unsupervised machine learning techniques** to the **Wholesale Customers Dataset** (from the UCI Machine Learning Repository) to uncover hidden customer segments. By analyzing customer annual spending across six product categories, the goal was to identify natural groupings of customers (e.g., supermarkets, restaurants, cafes) to help wholesale distributors **optimize delivery services, marketing strategies, and inventory planning**.  

## Problem Statement  
Wholesale distributors deal with a diverse set of customers, each with different purchasing behaviors. Without labels to guide learning, the challenge was to apply **clustering techniques** to:  
- Describe the variation in purchasing patterns.  
- Identify distinct customer segments.  
- Translate clusters into actionable business insights.  

## Dataset Description  
The dataset contains **440 samples** of annual spending across six continuous features (monetary units):  
- **Fresh** – annual spending on fresh products  
- **Milk** – annual spending on milk products  
- **Grocery** – annual spending on groceries  
- **Frozen** – annual spending on frozen products  
- **Detergents_Paper** – annual spending on detergents and paper products  
- **Delicatessen** – annual spending on delicatessen items  
 Features `Channel` (Horeca/Retail) and `Region` (Lisnon, Oporto, Other) were excluded from clustering.  

## Data Exploration & Preprocessing  
1. **Exploratory Data Analysis (EDA)**  
   - Visualized distributions, boxplots, and scatter matrices.  
   - Observed right-skewness across most features.  

2. **Feature Relevance**  
   - Regression tests showed some features (e.g., Grocery, Fresh) are predictable from others, while Milk contributed unique information.  

3. **Scaling & Normalization**  
   - Applied **logarithmic scaling** and **Box-Cox transformation** to reduce skewness.  
   - Confirmed approximate normality with probability plots.  

4. **Outlier Detection**  
   - Used **Tukey’s method (1.5 IQR)** to detect outliers.  
   - Removed only multi-feature outliers to preserve data integrity.  

## Dimensionality Reduction with PCA  
- Applied **Principal Component Analysis (PCA)** to transform the 6D feature space.  
- First two principal components explained **~70.8% of variance**, first four explained **~93.1%**.  
- PCA enabled 2D visualization and simplified cluster formation.  

## Clustering Approaches  

### K-Means Clustering  
- Tested values of *k* from 2 to 9.  
- Evaluated clusters with **silhouette score** and **SSE (elbow method)**.  
- **Best result: k = 2** with silhouette score ≈ **0.426**.  

### Gaussian Mixture Models (GMM)  
- Explored GMM clustering with 2–8 components.  
- Selected **n = 2** components based on silhouette scores.  
- Better captured **soft cluster memberships** (customers belonging partially to multiple segments).  

## Results & Cluster Interpretation  

Recovered cluster centers (inverse PCA + log transform) revealed two main customer segments:  

- **Segment 0: Supermarkets** 
  - High spending on **Milk, Grocery, Detergents_Paper, Delicatessen**.  
  - Stock essential items across categories.  

- **Segment 1: Restaurants** 🍴  
  - High spending on **Fresh and Frozen products**.  
  - Lower on Milk, Grocery, and Detergents_Paper.  
These findings aligned well with sample customers analyzed during EDA.  

## Business Impact  
- **Delivery Optimization**: Supermarkets and restaurants require different delivery frequencies (e.g., daily fresh vs. bulk groceries).  
- **Targeted Marketing**: Promotions can be customized by segment — detergents and packaged goods for supermarkets, fresh/frozen supplies for restaurants.  
- **Inventory Planning**: Improved forecasts of demand patterns reduce waste and enhance efficiency.  

## Tech Stack  
- **Python**  
- **Libraries:** NumPy, Pandas, Scikit-learn, Matplotlib, Seaborn, SciPy  
- **Methods:** PCA, K-Means, Gaussian Mixture Models, Outlier Detection, Box-Cox Transformation, Silhouette Analysis  

## How to Run  

1. Clone the repository:  
   ```bash
   git clone https://github.com/AkshadaBauskar/Unsupervised_Learning_Customer_Segments.git
   cd Unsupervised_Learning_Customer_Segments
