"""
Data Analysis Automation Scripts
Automated data analysis workflows for businesses using Python and machine learning.
"""

import pandas as pd
import numpy as np
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

from typing import Dict, List, Any, Optional, Tuple


class DataAnalyzer:
    """Automated data analysis engine for business insights."""

    def __init__(self, config: Optional[Dict] = None):
        self.config = config or {}
        self.data_sources: List[str] = []
        self.analysis_results: List[Dict] = []
        logger = logging.getLogger(__name__)

    def load_data(self, source: str, format: str = "csv") -> pd.DataFrame:
        """Load data from various sources."""
        if format == "csv":
            return pd.read_csv(source)
        elif format == "excel":
            return pd.read_excel(source)
        elif format == "json":
            return pd.read_json(source)
        elif format == "sql":
            # Would need database connection
            raise NotImplementedError("SQL loading not implemented")
        else:
            raise ValueError(f"Unsupported format: {format}")

    def clean_data(self, df: pd.DataFrame, cleaning_rules: Optional[Dict] = None) -> pd.DataFrame:
        """Automatically clean and preprocess data."""
        df_clean = df.copy()
        
        # Remove duplicates
        df_clean = df_clean.drop_duplicates()
        
        # Handle missing values
        for col in df_clean.columns:
            if df_clean[col].isnull().any():
                if df_clean[col].dtype in ['int64', 'float64']:
                    df_clean[col].fillna(df_clean[col].median(), inplace=True)
                else:
                    df_clean[col].fillna(df_clean[col].mode()[0], inplace=True)
        
        # Convert data types
        for col in df_clean.columns:
            if 'date' in col.lower():
                df_clean[col] = pd.to_datetime(df_clean[col], errors='coerce')
        
        return df_clean

    def segment_customers(self, df: pd.DataFrame, target_col: str, n_segments: int = 4) -> Dict:
        """Automate customer segmentation using K-means clustering."""
        # Prepare features
        features = df.select_dtypes(include=[np.number]).copy()
        
        # Standardize features
        scaler = StandardScaler()
        scaled_features = scaler.fit_transform(features)
        
        # Apply K-means
        kmeans = KMeans(n_clusters=n_segments, random_state=42)
        df['segment'] = kmeans.fit_predict(scaled_features)
        
        # Analyze segments
        segment_analysis = {}
        for segment in range(n_segments):
            segment_data = df[df['segment'] == segment]
            segment_analysis[f'segment_{segment}'] = {
                'size': len(segment_data),
                'avg_value': segment_data[target_col].mean(),
                'characteristics': self._describe_segment(segment_data, features.columns.tolist())
            }
        
        return {
            'segments': segment_analysis,
            'inertia': kmeans.inertia_,
            'silhouette_score': self._calculate_silhouette(scaled_features, df['segment'])
        }

    def forecast_sales(self, df: pd.DataFrame, date_col: str, value_col: str, 
                      periods: int = 12, confidence: float = 0.95) -> Dict:
        """Automate sales forecasting using time series analysis."""
        # Set date column as index
        df[date_col] = pd.to_datetime(df[date_col])
        df.set_index(date_col, inplace=True)
        
        # Resample to monthly if needed
        monthly_data = df[value_col].resample('M').sum()
        
        # Simple moving average forecast
        forecast = monthly_data.rolling(window=min(6, len(monthly_data)), min_periods=1).mean()
        
        # Calculate confidence intervals
        residuals = monthly_data - forecast
        std_residuals = residuals.std()
        
        forecast_results = {
            'historical': monthly_data.tolist(),
            'forecast': forecast.tolist(),
            'confidence_interval': std_residuals * 1.96,  # 95% CI
            'mae': abs(residuals).mean(),
            'rmse': np.sqrt((residuals ** 2).mean())
        }
        
        return forecast_results

    def analyze_financials(self, df: pd.DataFrame, ratios: List[str] = None) -> Dict:
        """Automate financial statement analysis."""
        if ratios is None:
            ratios = ['liquidity', 'profitability', 'efficiency', 'leverage']
        
        financial_analysis = {}
        
        for ratio in ratios:
            if ratio == 'liquidity':
                # Current ratio
                current_assets = df.get('current_assets', 0)
                current_liabilities = df.get('current_liabilities', 0)
                financial_analysis['current_ratio'] = current_assets / current_liabilities if current_liabilities > 0 else 0
                
                # Quick ratio
                inventory = df.get('inventory', 0)
                quick_ratio = (current_assets - inventory) / current_liabilities if current_liabilities > 0 else 0
                financial_analysis['quick_ratio'] = quick_ratio
                
            elif ratio == 'profitability':
                # Gross margin
                revenue = df.get('revenue', 0)
                cogs = df.get('cost_of_goods_sold', 0)
                financial_analysis['gross_margin'] = (revenue - cogs) / revenue if revenue > 0 else 0
                
                # Net margin
                net_income = df.get('net_income', 0)
                financial_analysis['net_margin'] = net_income / revenue if revenue > 0 else 0
                
            elif ratio == 'efficiency':
                # Inventory turnover
                cogs = df.get('cost_of_goods_sold', 0)
                avg_inventory = df.get('average_inventory', 0)
                financial_analysis['inventory_turnover'] = cogs / avg_inventory if avg_inventory > 0 else 0
                
                # Receivables turnover
                credit_sales = df.get('credit_sales', 0)
                avg_receivables = df.get('average_receivables', 0)
                financial_analysis['receivables_turnover'] = credit_sales / avg_receivables if avg_receivables > 0 else 0
                
            elif ratio == 'leverage':
                # Debt-to-equity
                total_debt = df.get('total_debt', 0)
                total_equity = df.get('total_equity', 0)
                financial_analysis['debt_to_equity'] = total_debt / total_equity if total_equity > 0 else 0
                
                # Interest coverage
                ebit = df.get('ebit', 0)
                interest_expense = df.get('interest_expense', 0)
                financial_analysis['interest_coverage'] = ebit / interest_expense if interest_expense > 0 else 0
        
        return financial_analysis

    def automated_analysis(self, config: Dict) -> Dict:
        """Run automated analysis based on configuration."""
        results = {
            'timestamp': datetime.now().isoformat(),
            'config': config,
            'analyses': [],
            'summary': {}
        }
        
        # Load data
        for source in config['data_sources']:
            df = self.load_data(source)
            df_clean = self.clean_data(df)
            
            # Run analyses based on config
            if 'segment_customers' in config.get('analyses', []):
                if 'target_variable' in config:
                    segment_result = self.segment_customers(df_clean, config['target_variable'])
                    results['analyses'].append({
                        'type': 'customer_segmentation',
                        'result': segment_result
                    })
            
            if 'forecast_sales' in config.get('analyses', []):
                if 'date_column' in config and 'value_column' in config:
                    forecast_result = self.forecast_sales(df_clean, config['date_column'], config['value_column'])
                    results['analyses'].append({
                        'type': 'sales_forecasting',
                        'result': forecast_result
                    })
        
        # Generate summary
        results['summary'] = self._generate_summary(results['analyses'])
        
        return results

    def _describe_segment(self, segment_data: pd.DataFrame, features: List[str]) -> Dict:
        """Describe characteristics of a customer segment."""
        description = {}
        for feature in features[:5]:  # Limit to top 5 features
            if feature in segment_data.columns:
                description[feature] = {
                    'mean': segment_data[feature].mean(),
                    'std': segment_data[feature].std(),
                    'min': segment_data[feature].min(),
                    'max': segment_data[feature].max()
                }
        return description

    def _calculate_silhouette(self, X, labels) -> float:
        """Calculate silhouette score for clustering."""
        from sklearn.metrics import silhouette_score
        return silhouette_score(X, labels)

    def _generate_summary(self, analyses: List[Dict]) -> Dict:
        """Generate summary of analysis results."""
        summary = {
            'total_analyses': len(analyses),
            'analysis_types': list(set(a['type'] for a in analyses)),
            'key_insights': []
        }
        
        for analysis in analyses:
            if analysis['type'] == 'customer_segmentation':
                segments = analysis['result']['segments']
                for seg_name, seg_data in segments.items():
                    summary['key_insights'].append(
                        f"{seg_name}: {seg_data['size']} customers, avg value: ${seg_data['avg_value']:.2f}"
                    )
            
            elif analysis['type'] == 'sales_forecasting':
                forecast = analysis['result']['forecast']
                if forecast:
                    summary['key_insights'].append(
                        f"Next period forecast: ${forecast[-1]:.2f}"
                    )
        
        return summary


def quick_start():
    """Quick start example."""
    analyzer = DataAnalyzer()
    
    # Create sample data
    np.random.seed(42)
    dates = pd.date_range('2023-01-01', periods=24, freq='M')
    sales_data = pd.DataFrame({
        'date': dates,
        'revenue': np.random.normal(50000, 10000, 24).cumsum(),
        'customers': np.random.randint(100, 500, 24),
        'churn_rate': np.random.uniform(0.05, 0.2, 24)
    })
    
    # Save sample data
    sales_data.to_csv('sample_sales.csv', index=False)
    
    # Run analysis
    config = {
        'data_sources': ['sample_sales.csv'],
        'analyses': ['segment_customers', 'forecast_sales'],
        'target_variable': 'revenue',
        'date_column': 'date',
        'value_column': 'revenue'
    }
    
    results = analyzer.automated_analysis(config)
    print(json.dumps(results, indent=2))
    return analyzer


if __name__ == "__main__":
    quick_start()
