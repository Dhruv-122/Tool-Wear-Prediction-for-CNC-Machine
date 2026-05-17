import pandas as pd
import numpy as np
from io import StringIO
import re
from typing import Union, Optional, Dict, Any

class IndustrialSensorDataProcessor:
    """
    A robust processor for industrial sensor data that handles various CSV formats.
    Features:
    - Automatic column name standardization
    - Handles commas in numbers (1,800 → 1800)
    - Processes pipe-delimited or markdown tables
    - Comprehensive data analysis
    """
    
    def __init__(self):
        self.common_columns = {
            'speed': ['speed', 'spindle_speed', 'rpm', 'symbol, speed', 'spindle'],
            'feed_rate': ['feed_rate', 'feed', 'f_rate', 'feedrate'],
            'vibration': ['vibration', 'vib', 'vibe', 'vibration_level'],
            'temperature': ['temperature', 'temp', 't', 'temp_c']
        }
    
    def preprocess_file(self, file_path_or_content: Union[str, StringIO]) -> Optional[pd.DataFrame]:
        """
        Process CSV files with flexible formatting
        Args:
            file_path_or_content: Either file path or file-like object
        Returns:
            Cleaned DataFrame or None if processing fails
        """
        try:
            # First try standard CSV reading
            try:
                df = pd.read_csv(file_path_or_content)
                if not df.empty:
                    return self._clean_dataframe(df)
            except Exception:
                pass
            
            # Fallback to advanced processing
            content = self._read_file_content(file_path_or_content)
            content = self._clean_content(content)
            
            df = pd.read_csv(StringIO(content))
            return self._clean_dataframe(df)
            
        except Exception as e:
            print(f"Processing error: {str(e)}")
            return None
    
    def _read_file_content(self, file_path_or_content: Union[str, StringIO]) -> str:
        """Read file content with proper handling"""
        if isinstance(file_path_or_content, str):
            with open(file_path_or_content, 'r') as f:
                return f.read()
        return file_path_or_content.getvalue()
    
    def _clean_content(self, content: str) -> str:
        """Apply all content cleaning steps"""
        content = self._remove_commas_in_numbers(content)
        content = self._convert_pipes_to_commas(content)
        content = self._remove_table_formatting(content)
        return content
    
    def _clean_dataframe(self, df: pd.DataFrame) -> pd.DataFrame:
        """Apply all DataFrame cleaning steps"""
        df = self.standardize_columns(df)
        df = df.apply(pd.to_numeric, errors='ignore')
        return df.dropna(how='all')
    
    def _remove_commas_in_numbers(self, content: str) -> str:
        return re.sub(r'(\d),(\d)', r'\1\2', content)
    
    def _convert_pipes_to_commas(self, content: str) -> str:
        return content.replace('|', ',')
    
    def _remove_table_formatting(self, content: str) -> str:
        lines = [line for line in content.split('\n') 
                if not any(line.startswith(c) for c in ('-', '=', '#')) 
                and '---' not in line]
        return '\n'.join(lines)
    
    def standardize_columns(self, df: pd.DataFrame) -> pd.DataFrame:
        """Standardize column names using common variants"""
        for standard_name, variants in self.common_columns.items():
            for variant in variants:
                if variant in df.columns:
                    df.rename(columns={variant: standard_name}, inplace=True)
        return df
    
    def analyze_data(self, df: pd.DataFrame) -> Dict[str, Any]:
        """
        Generate comprehensive analysis of the sensor data
        Returns:
            Dictionary containing:
            - basic_stats: Descriptive statistics
            - correlations: Correlation matrix
            - anomalies: Detected outliers
            - trends: Relationship trends
        """
        if df is None or df.empty:
            return {"error": "No valid data provided"}
            
        numeric_df = df.select_dtypes(include=np.number)
        
        return {
            'basic_stats': numeric_df.describe().to_dict(),
            'correlations': numeric_df.corr().to_dict(),
            'anomalies': self._detect_anomalies(numeric_df),
            'trends': self._identify_trends(numeric_df)
        }
    
    def _detect_anomalies(self, df: pd.DataFrame) -> Dict[str, list]:
        """Identify outliers using IQR method"""
        anomalies = {}
        for col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            lower_bound = q1 - (1.5 * iqr)
            upper_bound = q3 + (1.5 * iqr)
            
            anomalies[col] = df[
                (df[col] < lower_bound) | (df[col] > upper_bound)
            ].to_dict('records')
        return anomalies
    
    def _identify_trends(self, df: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
        """Calculate correlations between all numeric columns"""
        trends = {}
        cols = df.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                col1, col2 = cols[i], cols[j]
                corr = df[col1].corr(df[col2])
                trends[f"{col1}_vs_{col2}"] = {
                    'correlation': corr,
                    'interpretation': self._interpret_correlation(corr)
                }
        return trends
    
    @staticmethod
    def _interpret_correlation(value: float) -> str:
        abs_val = abs(value)
        if abs_val > 0.7: return "Strong relationship"
        if abs_val > 0.3: return "Moderate relationship"
        return "Weak or no relationship"