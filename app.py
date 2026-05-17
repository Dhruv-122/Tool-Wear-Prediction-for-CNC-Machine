# app.py - Industrial Sensor Data Processor with Tool Condition Monitoring
import streamlit as st
import pandas as pd
import numpy as np
from io import StringIO
import re

class IndustrialSensorDataProcessor:
    def __init__(self):
        self.common_columns = {
            'speed': ['speed', 'spindle_speed', 'rpm', 'symbol, speed'],
            'feed_rate': ['feed_rate', 'feed', 'f_rate'],
            'vibration': ['vibration', 'vib', 'vibe'],
            'temperature': ['temperature', 'temp', 't']
        }

    def preprocess_file(self, file_path_or_content):
        """Handle multiple file formats and clean data"""
        try:
            # Try direct CSV read first
            try:
                df = pd.read_csv(file_path_or_content)
                if not df.empty:
                    return self._clean_dataframe(df)
            except:
                pass
            
            # Fallback processing
            content = self._read_content(file_path_or_content)
            content = self._clean_content(content)
            df = pd.read_csv(StringIO(content))
            return self._clean_dataframe(df)
            
        except Exception as e:
            st.error(f"Processing error: {str(e)}")
            return None

    def _read_content(self, input_data):
        """Read content from file or text"""
        if hasattr(input_data, 'read'):
            return input_data.getvalue().decode('utf-8')
        return input_data

    def _clean_content(self, content):
        """Clean raw content before processing"""
        content = re.sub(r'(\d),(\d)', r'\1\2', content)  # Remove commas in numbers
        content = content.replace('|', ',')  # Convert pipes to commas
        lines = [line for line in content.split('\n') 
                if not any(line.startswith(c) for c in ('-', '=', '#')) 
                and '---' not in line]
        return '\n'.join(lines)

    def _clean_dataframe(self, df):
        """Standardize and clean DataFrame"""
        df = self.standardize_columns(df)
        return df.apply(pd.to_numeric, errors='ignore').dropna(how='all')

    def standardize_columns(self, df):
        """Normalize column names"""
        for standard_name, variants in self.common_columns.items():
            for variant in variants:
                if variant in df.columns:
                    df.rename(columns={variant: standard_name}, inplace=True)
        return df

    def predict_tool_condition(self, df):
        """
        Predict tool status based on vibration and temperature
        Thresholds can be adjusted as needed
        """
        predictions = []
        
        for _, row in df.iterrows():
            vib = row.get('vibration', 0)
            temp = row.get('temperature', 0)
            
            if pd.isna(vib) or pd.isna(temp):
                predictions.append("❓ Missing Data")
            elif vib > 1.0 or temp > 110:
                predictions.append("🚨 Change Tool (Critical)")
            elif vib > 0.8 or temp > 100:
                predictions.append("⚠️ Monitor Tool (Warning)")
            else:
                predictions.append("✅ Good Tool (Normal)")
        
        return predictions

    def analyze_data(self, df):
        """Generate comprehensive analysis"""
        if df is None or df.empty:
            return {"error": "No valid data provided"}
            
        numeric_df = df.select_dtypes(include=np.number)
        
        return {
            'basic_stats': numeric_df.describe(),
            'correlations': numeric_df.corr(),
            'anomalies': self._detect_anomalies(numeric_df),
            'trends': self._identify_trends(numeric_df)
        }

    def _detect_anomalies(self, df):
        """Find outliers using IQR method"""
        anomalies = {}
        for col in df.columns:
            q1 = df[col].quantile(0.25)
            q3 = df[col].quantile(0.75)
            iqr = q3 - q1
            bounds = (q1 - 1.5*iqr, q3 + 1.5*iqr)
            anomalies[col] = df[(df[col] < bounds[0]) | (df[col] > bounds[1])]
        return anomalies

    def _identify_trends(self, df):
        """Calculate column relationships"""
        trends = {}
        cols = df.columns
        for i in range(len(cols)):
            for j in range(i+1, len(cols)):
                col1, col2 = cols[i], cols[j]
                corr = df[col1].corr(df[col2])
                trends[f"{col1} vs {col2}"] = {
                    'correlation': corr,
                    'interpretation': "Strong" if abs(corr) > 0.7 else 
                                    "Moderate" if abs(corr) > 0.3 else 
                                    "Weak"
                }
        return trends

# Streamlit UI
def main():
    st.set_page_config(
        page_title="Industrial Data Processor",
        page_icon="⚙️",
        layout="wide"
    )
    
    st.title("⚙️ Industrial Sensor Data Processor")
    st.markdown("""
    Upload your sensor data to monitor tool condition and detect anomalies.
    The system automatically analyzes:
    - Vibration levels
    - Temperature readings
    - Tool wear patterns
    """)

    processor = IndustrialSensorDataProcessor()

    # File Upload Section
    uploaded_file = st.file_uploader("Upload CSV File", type=["csv", "txt"])
    
    if uploaded_file:
        with st.spinner("Processing data..."):
            df = processor.preprocess_file(uploaded_file)
            
            if df is not None:
                st.success("Data processed successfully!")
                
                # Display raw data
                with st.expander("📁 View Raw Data"):
                    st.dataframe(df, use_container_width=True)
                
                # Tool Condition Prediction
                st.subheader("🔧 Tool Condition Analysis")
                predictions = processor.predict_tool_condition(df)
                df['Tool Status'] = predictions
                
                # Summary stats
                status_counts = pd.Series(predictions).value_counts()
                cols = st.columns(3)
                cols[0].metric("Good Tools", status_counts.get("✅ Good Tool (Normal)", 0))
                cols[1].metric("Monitor Tools", status_counts.get("⚠️ Monitor Tool (Warning)", 0))
                cols[2].metric("Change Tools", status_counts.get("🚨 Change Tool (Critical)", 0))
                
                # Color-coded table
                st.dataframe(
                    df.style.apply(
                        lambda x: ['background: #ffdddd' if 'Change' in v else 
                                 'background: #fff3cd' if 'Monitor' in v else 
                                 'background: #ddffdd' for v in x],
                        subset=['Tool Status']
                    ),
                    use_container_width=True
                )
                
                # Detailed Analysis
                st.subheader("📊 Detailed Analysis")
                analysis = processor.analyze_data(df)
                
                tab1, tab2, tab3 = st.tabs(["Statistics", "Correlations", "Anomalies"])
                
                with tab1:
                    st.dataframe(analysis['basic_stats'], use_container_width=True)
                
                with tab2:
                    st.dataframe(analysis['correlations'], use_container_width=True)
                
                with tab3:
                    for col, anomalies in analysis['anomalies'].items():
                        if not anomalies.empty:
                            st.warning(f"**{col}** - {len(anomalies)} anomalies detected")
                            st.dataframe(anomalies, use_container_width=True)
                
                # Recommendations
                st.subheader("🛠️ Maintenance Recommendations")
                if "🚨 Change Tool (Critical)" in predictions:
                    st.error("""
                    **Immediate Action Required:**
                    - Stop machine and inspect cutting tools
                    - Check for excessive wear or damage
                    - Replace tools showing critical wear
                    """)
                if "⚠️ Monitor Tool (Warning)" in predictions:
                    st.warning("""
                    **Warning Signs Detected:**
                    - Increase monitoring frequency
                    - Schedule tool inspection soon
                    - Check coolant and lubrication
                    """)
                if "✅ Good Tool (Normal)" in predictions:
                    st.success("""
                    **Normal Operation Detected:**
                    - Continue regular maintenance schedule
                    - Monitor for gradual changes in values
                    """)

if __name__ == "__main__":
    main()