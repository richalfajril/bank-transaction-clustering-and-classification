import streamlit as st
import pandas as pd
import numpy as np
import joblib
from sklearn.preprocessing import LabelEncoder
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings

# Set matplotlib to use non-interactive backend to avoid caching issues
plt.switch_backend('Agg')

# Suppress scikit-learn version warning and streamlit deprecation warnings
warnings.filterwarnings('ignore', category=UserWarning, module='sklearn')
warnings.filterwarnings('ignore', message='.*use_container_width.*')
warnings.filterwarnings('ignore', message='.*Glyph.*missing from font.*')
st.set_page_config(
    page_title="Bank Transaction Classification",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
    <style>
    .main {
        padding: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1.5rem;
        border-radius: 0.5rem;
        margin: 1rem 0;
    }
    </style>
""", unsafe_allow_html=True)

# Load model and data for reference
@st.cache_resource
def load_model():
    """Load the trained Random Forest model"""
    try:
        model = joblib.load('explore_random_forest_classification.h5')
        return model
    except FileNotFoundError:
        st.error("Model file not found: explore_random_forest_classification.h5")
        return None

@st.cache_data
def load_reference_data():
    """Load reference data for encoding"""
    try:
        data = pd.read_csv('data_clustering.csv')
        data_inverse = pd.read_csv('data_clustering_inverse.csv')
        return data, data_inverse
    except FileNotFoundError:
        st.error("Data file not found")
        return None, None

# Category mapping dan descriptions (based on Cluster Profiles)
CATEGORY_MAP = {
    0: "🟣 Category A - Retirees (Conservative & Stable)",
    1: "🔵 Category B - Engineers (Professional & Stable)",
    2: "🟢 Category C - Students (Digitally Active)",
    3: "🟡 Category D - Doctors (High-Value Premium)"
}

CATEGORY_DESCRIPTIONS = {
    0: "🟣 Retirees Pattern - Conservative transactions with ATM preference. Stable, modest balances ($3,411 avg). Routine and controlled patterns. Low-Medium fraud risk.",
    1: "🔵 Engineers Pattern - Professional transactions with branch preference. Large, stable balances ($7,254 avg). Structured and planned patterns. Low fraud risk, High business value.",
    2: "🟢 Students Pattern - Digital-active transactions online. Low balances ($2,612 avg). Fast and repetitive patterns. HIGH fraud risk - requires advanced detection.",
    3: "🟡 Doctors Pattern - Premium transactions via ATM. Very high balances ($7,305 avg). Stable and predictable patterns. Medium fraud risk, Very High business value."
}

# Cluster Information & Insights
CLUSTER_PROFILES = {
    0: {
        "name": "🟣 Cluster 1: Retirees - ATM & Medium Balance",
        "professions": "Pensiunan",
        "channel": "ATM",
        "size": 488,
        "avg_age": 47.8,
        "avg_balance": 3411,
        "avg_transaction": 265,
        "duration": "~123s",
        "risk_level": "Low-Medium",
        "business_value": "Medium",
        "character": "Conservative & Stable",
        "characteristics": [
            "Reliant on ATM as primary transaction channel",
            "Medium transaction amounts",
            "Stable and modest balance",
            "Routine and controlled transaction patterns"
        ],
        "business_focus": [
            "Pension savings products",
            "Stable withdrawal services",
            "Light health insurance",
            "Short-term deposits"
        ],
        "security_measures": [
            "Enhanced ATM security",
            "SMS verification for large transactions",
            "Daily withdrawal limits",
            "Biometric authentication"
        ]
    },
    1: {
        "name": "🔵 Cluster 2: Engineers - Branch & High Balance",
        "professions": "Engineer",
        "channel": "Branch",
        "size": 751,
        "avg_age": 45.5,
        "avg_balance": 7254,
        "avg_transaction": 250,
        "risk_level": "Low",
        "business_value": "High",
        "character": "Professional & Stable",
        "characteristics": [
            "Prefer offline transactions at branch offices",
            "Large and stable balance",
            "Structured and planned transaction patterns",
            "Personal interaction preference"
        ],
        "business_focus": [
            "Investment products",
            "Property ownership loans",
            "Wealth management",
            "Life insurance"
        ],
        "security_measures": [
            "In-person verification for account changes",
            "Two-factor authentication",
            "Unusual transfer monitoring",
            "Background verification"
        ]
    },
    2: {
        "name": "🟢 Cluster 3: Students - Online & Low Balance",
        "professions": "Student",
        "channel": "Online",
        "size": 627,
        "avg_age": 39.3,
        "avg_balance": 2612,
        "avg_transaction": 259,
        "risk_level": "HIGH ⚠️",
        "business_value": "Medium (Future Potential)",
        "character": "Digitally Active",
        "characteristics": [
            "Heavy reliance on online transactions",
            "Low balance with high transaction mobility",
            "Fast and repetitive transaction patterns",
            "High anomaly potential (logins, IP, devices)"
        ],
        "business_focus": [
            "E-wallet and digital payment products",
            "Digital debit cards",
            "Micro-lending",
            "Cashback programs",
            "Budgeting features"
        ],
        "security_measures": [
            "Real-time ML-based fraud detection",
            "Mandatory multi-factor authentication",
            "Device fingerprinting",
            "Behavioral analytics",
            "IP whitelisting options",
            "Transaction velocity checking",
            "Immediate alert system"
        ]
    },
    3: {
        "name": "🟡 Cluster 4: Doctors - ATM & Very High Balance",
        "professions": "Doctor",
        "channel": "ATM",
        "size": 367,
        "avg_age": 47.3,
        "avg_balance": 7305,
        "avg_transaction": 249,
        "risk_level": "Medium",
        "business_value": "Very High",
        "character": "High-Value Premium",
        "characteristics": [
            "Prioritize speed through ATM transactions",
            "Consistently high balance",
            "Stable and predictable transaction patterns",
            "High-income professional segment"
        ],
        "business_focus": [
            "Premium insurance (health, life, property)",
            "Medical practice loans",
            "Low-medium risk investments",
            "Fixed income products",
            "Real estate investments"
        ],
        "security_measures": [
            "White-list management for high-value accounts",
            "Anomaly detection for large balances",
            "Immediate notification for suspicious transactions",
            "Dedicated fraud investigation team",
            "Biometric + PIN for large transactions"
        ]
    }
}

def get_category_label(class_num):
    """Get category label"""
    return CATEGORY_MAP.get(int(class_num), f"Unknown Category {class_num}")

def get_category_description(class_num):
    """Get category description"""
    return CATEGORY_DESCRIPTIONS.get(int(class_num), "No description available")

# Initialize model
model = load_model()
reference_data, data_inverse = load_reference_data()

# Helper function to safely display plots
def safe_pyplot(fig):
    """Display plot and clear matplotlib cache"""
    st.pyplot(fig)
    plt.close(fig)

@st.cache_resource
def create_label_encoders(data_inverse):
    """Create and fit label encoders"""
    from sklearn.preprocessing import LabelEncoder
    le_type = LabelEncoder()
    le_channel = LabelEncoder()
    le_occupation = LabelEncoder()
    
    le_type.fit(data_inverse['TransactionType'].unique())
    le_channel.fit(data_inverse['Channel'].unique())
    le_occupation.fit(data_inverse['CustomerOccupation'].unique())
    
    return le_type, le_channel, le_occupation

def normalize_input(amount, age, duration, balance, data_inverse):
    """Normalize input values based on training data"""
    amount_min = data_inverse['TransactionAmount'].min()
    amount_max = data_inverse['TransactionAmount'].max()
    age_min = data_inverse['CustomerAge'].min()
    age_max = data_inverse['CustomerAge'].max()
    duration_min = data_inverse['TransactionDuration'].min()
    duration_max = data_inverse['TransactionDuration'].max()
    balance_min = data_inverse['AccountBalance'].min()
    balance_max = data_inverse['AccountBalance'].max()
    
    norm_amount = np.clip((amount - amount_min) / (amount_max - amount_min), 0, 1)
    norm_age = np.clip((age - age_min) / (age_max - age_min), 0, 1)
    norm_duration = np.clip((duration - duration_min) / (duration_max - duration_min), 0, 1)
    norm_balance = np.clip((balance - balance_min) / (balance_max - balance_min), 0, 1)
    
    return norm_amount, norm_age, norm_duration, norm_balance, {
        'amount': (amount_min, amount_max),
        'age': (age_min, age_max),
        'duration': (duration_min, duration_max),
        'balance': (balance_min, balance_max)
    }

def validate_input(amount, age, duration, balance, data_inverse):
    """Validate input values and return warnings"""
    warnings_list = []
    amount_min, amount_max = data_inverse['TransactionAmount'].min(), data_inverse['TransactionAmount'].max()
    age_min, age_max = data_inverse['CustomerAge'].min(), data_inverse['CustomerAge'].max()
    duration_min, duration_max = data_inverse['TransactionDuration'].min(), data_inverse['TransactionDuration'].max()
    balance_min, balance_max = data_inverse['AccountBalance'].min(), data_inverse['AccountBalance'].max()
    
    if amount < amount_min or amount > amount_max:
        warnings_list.append(f"⚠️ Amount ${amount:,.0f} is outside training range (${amount_min:,.0f} - ${amount_max:,.0f})")
    if age < age_min or age > age_max:
        warnings_list.append(f"⚠️ Age {age} is outside training range ({age_min:.0f} - {age_max:.0f})")
    if duration < duration_min or duration > duration_max:
        warnings_list.append(f"⚠️ Duration {duration}s is outside training range ({duration_min:.0f} - {duration_max:.0f}s)")
    if balance < balance_min or balance > balance_max:
        warnings_list.append(f"⚠️ Balance ${balance:,.0f} is outside training range (${balance_min:,.0f} - ${balance_max:,.0f})")
    
    return warnings_list

# Initialize session state for page navigation
if 'current_page' not in st.session_state:
    st.session_state.current_page = "🏠 Home"

# Sidebar Navigation
st.sidebar.title("🏦 Bank Transaction Classification")
st.sidebar.markdown("---")

# Custom CSS for sidebar buttons
st.sidebar.markdown("""
    <style>
    .sidebar-button {
        width: 100%;
        padding: 12px 16px;
        margin-bottom: 8px;
        border: 2px solid #e0e0e0;
        border-radius: 8px;
        background-color: #f8f9fa;
        cursor: pointer;
        font-size: 14px;
        font-weight: 500;
        text-align: left;
        transition: all 0.3s ease;
    }
    .sidebar-button:hover {
        background-color: #e8eef7;
        border-color: #3498db;
    }
    .sidebar-button.active {
        background-color: #3498db;
        color: white;
        border-color: #3498db;
    }
    </style>
""", unsafe_allow_html=True)

# Navigation buttons
nav_items = [
    ("🏠 Home", "home"),
    ("📊 Single Prediction", "single"),
    ("📈 Batch Prediction", "batch"),
    ("📉 Data Analysis", "analysis"),
    ("🎯 Model Performance", "performance"),
    ("🔬 Cluster Analysis", "cluster"),
    ("📋 Prediction History", "history")
]

st.sidebar.markdown("**Navigation Menu**")

for label, key in nav_items:
    is_active = st.session_state.current_page == label
    button_style = "active" if is_active else ""
    
    if st.sidebar.button(
        label,
        key=f"nav_{key}",
        use_container_width=True,
        type="primary" if is_active else "secondary"
    ):
        st.session_state.current_page = label
        st.rerun()

st.sidebar.markdown("---")

# Settings section
st.sidebar.subheader("⚙️ Settings")
theme_option = st.sidebar.select_slider(
    "Theme Brightness",
    options=["Dark", "Normal", "Light"],
    value="Normal"
)

st.sidebar.markdown("---")
st.sidebar.info("""
    **Quick Tips:**
    - Use Single Prediction for individual transactions
    - Batch Prediction for multiple records
    - Check Cluster Analysis for customer insights
""")

page = st.session_state.current_page

# Main content
if page == "🏠 Home":
    st.title("🏦 Bank Transaction Classification System")
    st.markdown("---")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        st.metric("Model Type", "Random Forest")
    with col2:
        st.metric("Features", "7")
    with col3:
        st.metric("Status", "Active ✓")
    
    st.markdown("---")
    
    st.subheader("📋 System Overview")
    st.info("""
    This system classifies bank transactions based on multiple features:
    
    **Input Features:**
    - 💰 Transaction Amount: The monetary value of the transaction
    - 🔄 Transaction Type: Type of transaction (e.g., Transfer, Deposit, Withdrawal)
    - 📱 Channel: Method used (e.g., Mobile, ATM, Online)
    - 👤 Customer Age: Age of the customer
    - 💼 Customer Occupation: Professional field of the customer
    - ⏱️ Transaction Duration: Time taken to complete transaction
    - 🏧 Account Balance: Current balance in the account
    
    **Output:**
    Classification into different transaction categories based on the trained model.
    """)
    
    st.markdown("---")
    st.subheader("🚀 How to Use")
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("""
        ### Single Prediction
        - Enter transaction details manually
        - Get instant classification result
        - View prediction confidence
        """)
    
    with col2:
        st.markdown("""
        ### Batch Prediction
        - Upload CSV file with multiple transactions
        - Process all records at once
        - Download results as CSV
        """)

elif page == "📊 Single Prediction":
    st.title("📊 Single Transaction Prediction")
    st.markdown("---")
    
    if model is None or data_inverse is None:
        st.error("Model or data could not be loaded. Please check the files.")
    else:
        # Show input ranges from training data
        with st.expander("ℹ️ Expected Input Ranges (from Training Data)"):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Amount:** $ {data_inverse['TransactionAmount'].min():,.0f} - $ {data_inverse['TransactionAmount'].max():,.0f}")
                st.write(f"**Age:** {data_inverse['CustomerAge'].min():.0f} - {data_inverse['CustomerAge'].max():.0f} years")
            with col2:
                st.write(f"**Duration:** {data_inverse['TransactionDuration'].min():.0f} - {data_inverse['TransactionDuration'].max():.0f}s")
                st.write(f"**Balance:** $ {data_inverse['AccountBalance'].min():,.0f} - $ {data_inverse['AccountBalance'].max():,.0f}")
        
        st.markdown("---")
        
        # Create two columns for input
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Transaction Details")
            
            transaction_amount = st.number_input(
                "💰 Transaction Amount ($)",
                min_value=0.0,
                max_value=float(data_inverse['TransactionAmount'].max()) * 2,
                value=float(data_inverse['TransactionAmount'].median()),
                step=100.0
            )
            
            transaction_type = st.selectbox(
                "🔄 Transaction Type",
                sorted(data_inverse['TransactionType'].unique())
            )
            
            channel = st.selectbox(
                "📱 Channel",
                sorted(data_inverse['Channel'].unique())
            )
            
            customer_age = st.number_input(
                "👤 Customer Age",
                min_value=10,
                max_value=120,
                value=int(data_inverse['CustomerAge'].median()),
                step=1
            )
        
        with col2:
            st.subheader("Additional Information")
            
            occupation = st.selectbox(
                "💼 Customer Occupation",
                sorted(data_inverse['CustomerOccupation'].unique())
            )
            
            transaction_duration = st.number_input(
                "⏱️ Transaction Duration (seconds)",
                min_value=0.0,
                max_value=float(data_inverse['TransactionDuration'].max()) * 2,
                value=float(data_inverse['TransactionDuration'].median()),
                step=10.0
            )
            
            account_balance = st.number_input(
                "🏧 Account Balance ($)",
                min_value=0.0,
                max_value=float(data_inverse['AccountBalance'].max()) * 2,
                value=float(data_inverse['AccountBalance'].median()),
                step=1000.0
            )
        
        st.markdown("---")
        
        # Make prediction button
        if st.button("🔍 Classify Transaction", use_container_width=True):
            # Validate input
            warnings_list = validate_input(transaction_amount, customer_age, transaction_duration, account_balance, data_inverse)
            
            if warnings_list:
                for warning in warnings_list:
                    st.warning(warning)
            
            # Normalize input
            norm_amount, norm_age, norm_duration, norm_balance, ranges = normalize_input(
                transaction_amount, customer_age, transaction_duration, account_balance, data_inverse
            )
            
            # Get label encoders
            le_type, le_channel, le_occupation = create_label_encoders(data_inverse)
            
            try:
                # Encode categorical variables
                encoded_type = le_type.transform([transaction_type])[0]
                encoded_channel = le_channel.transform([channel])[0]
                encoded_occupation = le_occupation.transform([occupation])[0]
                
                # Prepare input data
                input_data_encoded = pd.DataFrame({
                    'TransactionAmount': [norm_amount],
                    'TransactionType': [encoded_type],
                    'Channel': [encoded_channel],
                    'CustomerAge': [norm_age],
                    'CustomerOccupation': [encoded_occupation],
                    'TransactionDuration': [norm_duration],
                    'AccountBalance': [norm_balance]
                })
                
                # Reorder columns to match training data
                input_data_encoded = input_data_encoded[reference_data.drop('Target', axis=1).columns]
                
                # Make prediction
                prediction = model.predict(input_data_encoded)[0]
                probabilities = model.predict_proba(input_data_encoded)[0]
                
                # Get category label and description
                category_label = get_category_label(prediction)
                category_desc = get_category_description(prediction)
                confidence = np.max(probabilities) * 100
                
                # Add to history
                if 'prediction_history' not in st.session_state:
                    st.session_state.prediction_history = []
                
                st.session_state.prediction_history.append({
                    'Timestamp': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
                    'Amount': transaction_amount,
                    'Type': transaction_type,
                    'Channel': channel,
                    'Age': customer_age,
                    'Occupation': occupation,
                    'Predicted_Category': category_label,
                    'Confidence': confidence / 100
                })
                
                # Display results
                st.markdown("---")
                st.subheader("📈 Classification Result")
                
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    st.success(f"### {category_label}")
                    st.info(category_desc)
                
                with col2:
                    st.metric("Confidence", f"{confidence:.2f}%")
                
                st.markdown("---")
                st.subheader("📊 Class Probabilities")
                
                # Create probability dataframe with labels
                classes = model.classes_
                class_labels = [get_category_label(c) for c in classes]
                prob_df = pd.DataFrame({
                    'Class': classes,
                    'Category': class_labels,
                    'Probability': probabilities
                }).sort_values('Probability', ascending=False)
                
                # Display as bar chart
                fig, ax = plt.subplots(figsize=(12, 5))
                colors = ['#2ecc71' if p == np.max(probabilities) else '#3498db' 
                         for p in prob_df['Probability']]
                bars = ax.barh(prob_df['Category'], prob_df['Probability'], color=colors)
                ax.set_xlabel('Probability', fontsize=12)
                ax.set_title('Classification Probabilities by Category', fontsize=14, fontweight='bold')
                ax.set_xlim(0, 1)
                
                # Add value labels
                for i, (idx, row) in enumerate(prob_df.iterrows()):
                    ax.text(row['Probability'] + 0.02, i, f"{row['Probability']:.2%}", 
                           va='center', fontsize=10)
                
                plt.tight_layout()
                safe_pyplot(fig)
                
                st.markdown("---")
                st.subheader("📋 Input Summary")
                
                summary_col1, summary_col2 = st.columns(2)
                
                with summary_col1:
                    st.write(f"**Transaction Amount:** $ {transaction_amount:,.0f}")
                    st.write(f"**Transaction Type:** {transaction_type}")
                    st.write(f"**Channel:** {channel}")
                    st.write(f"**Customer Age:** {customer_age} years")
                
                with summary_col2:
                    st.write(f"**Occupation:** {occupation}")
                    st.write(f"**Duration:** {transaction_duration:.0f} seconds")
                    st.write(f"**Account Balance:** $ {account_balance:,.0f}")
                
                st.success("✅ Prediction added to history!")
                
            except Exception as e:
                st.error(f"Error during prediction: {str(e)}")

elif page == "📈 Batch Prediction":
    st.title("📈 Batch Transaction Prediction")
    st.markdown("---")
    
    if model is None or data_inverse is None:
        st.error("Model or data could not be loaded. Please check the files.")
    else:
        st.info("Upload a CSV file with the following columns: TransactionAmount, TransactionType, Channel, CustomerAge, CustomerOccupation, TransactionDuration, AccountBalance")
        
        uploaded_file = st.file_uploader("Choose a CSV file", type="csv")
        
        if uploaded_file is not None:
            try:
                # Read uploaded file
                df = pd.read_csv(uploaded_file)
                
                st.subheader("📋 Data Preview")
                st.dataframe(df.head(10), width='stretch')
                
                st.write(f"Total records: **{len(df)}**")
                
                # Make predictions
                if st.button("🔍 Classify All Transactions", use_container_width=True):
                    with st.spinner("Processing transactions..."):
                        # Get label encoders
                        le_type, le_channel, le_occupation = create_label_encoders(data_inverse)
                        
                        # Prepare data for encoding
                        df_encoded = df.copy()
                        
                        # Normalize numerical features
                        amount_min, amount_max = data_inverse['TransactionAmount'].min(), data_inverse['TransactionAmount'].max()
                        age_min, age_max = data_inverse['CustomerAge'].min(), data_inverse['CustomerAge'].max()
                        duration_min, duration_max = data_inverse['TransactionDuration'].min(), data_inverse['TransactionDuration'].max()
                        balance_min, balance_max = data_inverse['AccountBalance'].min(), data_inverse['AccountBalance'].max()
                        
                        df_encoded['TransactionAmount'] = np.clip((df['TransactionAmount'] - amount_min) / (amount_max - amount_min), 0, 1)
                        df_encoded['CustomerAge'] = np.clip((df['CustomerAge'] - age_min) / (age_max - age_min), 0, 1)
                        df_encoded['TransactionDuration'] = np.clip((df['TransactionDuration'] - duration_min) / (duration_max - duration_min), 0, 1)
                        df_encoded['AccountBalance'] = np.clip((df['AccountBalance'] - balance_min) / (balance_max - balance_min), 0, 1)
                        
                        # Transform categorical variables
                        try:
                            df_encoded['TransactionType'] = le_type.transform(df['TransactionType'])
                            df_encoded['Channel'] = le_channel.transform(df['Channel'])
                            df_encoded['CustomerOccupation'] = le_occupation.transform(df['CustomerOccupation'])
                        except ValueError as e:
                            st.error(f"Encoding error: {str(e)}")
                            st.stop()
                        
                        # Reorder columns
                        df_encoded = df_encoded[reference_data.drop('Target', axis=1).columns]
                        
                        # Make predictions
                        predictions = model.predict(df_encoded)
                        probabilities = model.predict_proba(df_encoded)
                        
                        # Add predictions to original dataframe with category labels
                        result_df = df.copy()
                        result_df['Predicted_Category'] = [get_category_label(p) for p in predictions]
                        result_df['Confidence'] = np.max(probabilities, axis=1)
                        
                        st.markdown("---")
                        st.subheader("✅ Prediction Results")
                        
                        # Add filtering options
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            confidence_filter = st.slider("Filter by minimum confidence:", 0.0, 1.0, 0.0, 0.05)
                        with col2:
                            selected_categories = st.multiselect("Filter by category:", 
                                                                  result_df['Predicted_Category'].unique(),
                                                                  default=result_df['Predicted_Category'].unique())
                        with col3:
                            st.write("")
                        
                        # Apply filters
                        filtered_df = result_df[
                            (result_df['Confidence'] >= confidence_filter) & 
                            (result_df['Predicted_Category'].isin(selected_categories))
                        ]
                        
                        st.dataframe(filtered_df, width='stretch')
                        st.write(f"Showing **{len(filtered_df)}** of **{len(result_df)}** records")
                        
                        # Statistics
                        st.markdown("---")
                        st.subheader("📊 Prediction Statistics")
                        
                        col1, col2, col3, col4 = st.columns(4)
                        
                        with col1:
                            st.metric("Total Predictions", len(result_df))
                        
                        with col2:
                            avg_confidence = result_df['Confidence'].mean() * 100
                            st.metric("Average Confidence", f"{avg_confidence:.2f}%")
                        
                        with col3:
                            st.metric("Unique Categories", result_df['Predicted_Category'].nunique())
                        
                        with col4:
                            high_confidence = (result_df['Confidence'] >= 0.8).sum()
                            st.metric("High Confidence (≥80%)", high_confidence)
                        
                        st.markdown("---")
                        st.subheader("📈 Category Distribution")
                        
                        # Class distribution
                        class_dist = result_df['Predicted_Category'].value_counts()
                        
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            fig, ax = plt.subplots(figsize=(12, 5))
                            class_dist.plot(kind='bar', ax=ax, color='#3498db')
                            ax.set_title('Distribution of Predicted Categories', fontsize=14, fontweight='bold')
                            ax.set_xlabel('Category', fontsize=12)
                            ax.set_ylabel('Count', fontsize=12)
                            plt.xticks(rotation=45, ha='right')
                            plt.tight_layout()
                            safe_pyplot(fig)
                        
                        with col2:
                            st.write("**Category Counts:**")
                            for cat, count in class_dist.items():
                                percentage = (count / len(result_df)) * 100
                                st.write(f"{cat}: {count} ({percentage:.1f}%)")
                        
                        # Download results
                        st.markdown("---")
                        st.subheader("💾 Download Results")
                        
                        col1, col2, col3 = st.columns(3)
                        
                        with col1:
                            csv = result_df.to_csv(index=False)
                            st.download_button(
                                label="📥 CSV",
                                data=csv,
                                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                                mime="text/csv"
                            )
                        
                        with col2:
                            json_data = result_df.to_json(orient='records', indent=2)
                            st.download_button(
                                label="📥 JSON",
                                data=json_data,
                                file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                                mime="application/json"
                            )
                        
                        with col3:
                            try:
                                excel_buffer = pd.ExcelWriter('/tmp/predictions.xlsx', engine='openpyxl')
                                result_df.to_excel(excel_buffer, index=False, sheet_name='Predictions')
                                excel_buffer.close()
                                with open('/tmp/predictions.xlsx', 'rb') as f:
                                    excel_data = f.read()
                                st.download_button(
                                    label="📥 Excel",
                                    data=excel_data,
                                    file_name=f"predictions_{datetime.now().strftime('%Y%m%d_%H%M%S')}.xlsx",
                                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
                                )
                            except:
                                st.warning("Excel export requires openpyxl. Install with: pip install openpyxl")
                        
            except Exception as e:
                st.error(f"Error processing file: {str(e)}")

elif page == "📉 Data Analysis":
    st.title("📉 Data Analysis & Model Information")
    st.markdown("---")
    
    if reference_data is None:
        st.error("Could not load reference data.")
    else:
        tab1, tab2, tab3 = st.tabs(["📊 Dataset Overview", "📈 Feature Distribution", "🔍 Model Info"])
        
        with tab1:
            st.subheader("Dataset Statistics")
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.metric("Total Records", len(reference_data))
            
            with col2:
                st.metric("Total Features", len(reference_data.columns) - 1)
            
            with col3:
                st.metric("Classes", reference_data['Target'].nunique())
            
            st.markdown("---")
            st.subheader("Data Summary")
            
            # Display statistics
            st.write("**Numerical Features:**")
            st.dataframe(reference_data.describe(), width='stretch')
            
            st.markdown("---")
            st.write("**Categorical Features:**")
            
            cat_cols = ['TransactionType', 'Channel', 'CustomerOccupation']
            
            for col in cat_cols:
                st.write(f"**{col}:** {reference_data[col].nunique()} unique values")
                value_counts = reference_data[col].value_counts()
                st.dataframe(value_counts, width='stretch')
                st.markdown("---")
        
        with tab2:
            st.subheader("Feature Distributions")
            
            # Numerical features
            num_cols = ['TransactionAmount', 'CustomerAge', 'TransactionDuration', 'AccountBalance']
            
            col1, col2 = st.columns(2)
            
            for i, col in enumerate(num_cols):
                if i % 2 == 0:
                    with col1:
                        fig, ax = plt.subplots(figsize=(8, 5))
                        reference_data[col].hist(bins=30, ax=ax, color='#3498db', edgecolor='black')
                        ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
                        ax.set_xlabel(col, fontsize=10)
                        ax.set_ylabel('Frequency', fontsize=10)
                        plt.tight_layout()
                        safe_pyplot(fig)
                else:
                    with col2:
                        fig, ax = plt.subplots(figsize=(8, 5))
                        reference_data[col].hist(bins=30, ax=ax, color='#2ecc71', edgecolor='black')
                        ax.set_title(f'Distribution of {col}', fontsize=12, fontweight='bold')
                        ax.set_xlabel(col, fontsize=10)
                        ax.set_ylabel('Frequency', fontsize=10)
                        plt.tight_layout()
                        safe_pyplot(fig)
            
            # Categorical features
            st.markdown("---")
            st.subheader("Categorical Feature Distributions")
            
            cat_cols = ['TransactionType', 'Channel', 'CustomerOccupation']
            
            for cat_col in cat_cols:
                fig, ax = plt.subplots(figsize=(10, 5))
                reference_data[cat_col].value_counts().plot(kind='bar', ax=ax, color='#9b59b6')
                ax.set_title(f'Distribution of {cat_col}', fontsize=12, fontweight='bold')
                ax.set_xlabel(cat_col, fontsize=10)
                ax.set_ylabel('Count', fontsize=10)
                plt.xticks(rotation=45, ha='right')
                plt.tight_layout()
                safe_pyplot(fig)
        
        with tab3:
            st.subheader("Model Information")
            
            if model is not None:
                col1, col2 = st.columns(2)
                
                with col1:
                    st.write("""
                    **Model Type:** Random Forest Classifier
                    
                    **Features:** 7
                    
                    **Data Source:** data_clustering.csv
                    """)
                
                with col2:
                    if hasattr(model, 'n_estimators'):
                        st.write(f"**Number of Trees:** {model.n_estimators}")
                    
                    if hasattr(model, 'max_depth'):
                        st.write(f"**Max Depth:** {model.max_depth}")
                    
                    if hasattr(model, 'n_features_in_'):
                        st.write(f"**Input Features:** {model.n_features_in_}")
                
                st.markdown("---")
                st.subheader("Feature Importance")
                
                if hasattr(model, 'feature_importances_'):
                    features = reference_data.drop('Target', axis=1).columns
                    importances = model.feature_importances_
                    
                    # Create feature importance dataframe
                    feature_imp_df = pd.DataFrame({
                        'Feature': features,
                        'Importance': importances
                    }).sort_values('Importance', ascending=False)
                    
                    # Plot feature importance
                    fig, ax = plt.subplots(figsize=(10, 6))
                    ax.barh(feature_imp_df['Feature'], feature_imp_df['Importance'], color='#e74c3c')
                    ax.set_xlabel('Importance Score', fontsize=12)
                    ax.set_title('Feature Importance in Random Forest Model', fontsize=14, fontweight='bold')
                    plt.tight_layout()
                    safe_pyplot(fig)
                    
                    st.dataframe(feature_imp_df, width='stretch')

elif page == "🎯 Model Performance":
    st.title("🎯 Model Performance Metrics")
    st.markdown("---")
    
    if model is None or reference_data is None:
        st.error("Model or data could not be loaded.")
    else:
        from sklearn.metrics import confusion_matrix, roc_curve, auc, classification_report, accuracy_score, precision_score, recall_score, f1_score
        from sklearn.preprocessing import label_binarize
        
        st.info("Model performance metrics evaluated on training data. Note: For production, these should be evaluated on a separate test set.")
        
        # Calculate predictions on full dataset
        X = reference_data.drop('Target', axis=1)
        y_true = reference_data['Target']
        y_pred = model.predict(X)
        y_pred_proba = model.predict_proba(X)
        
        # Overall Metrics
        st.subheader("📊 Overall Performance Metrics")
        
        accuracy = accuracy_score(y_true, y_pred)
        macro_precision = precision_score(y_true, y_pred, average='macro', zero_division=0)
        macro_recall = recall_score(y_true, y_pred, average='macro', zero_division=0)
        macro_f1 = f1_score(y_true, y_pred, average='macro', zero_division=0)
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Accuracy", f"{accuracy:.4f}")
        with col2:
            st.metric("Avg Precision", f"{macro_precision:.4f}")
        with col3:
            st.metric("Avg Recall", f"{macro_recall:.4f}")
        with col4:
            st.metric("Avg F1-Score", f"{macro_f1:.4f}")
        
        st.markdown("---")
        
        # Confusion Matrix
        st.subheader("🔲 Confusion Matrix")
        cm = confusion_matrix(y_true, y_pred)
        
        fig, ax = plt.subplots(figsize=(8, 6))
        im = ax.imshow(cm, cmap='Blues', aspect='auto')
        
        # Set ticks and labels
        classes = model.classes_
        ax.set_xticks(range(len(classes)))
        ax.set_yticks(range(len(classes)))
        ax.set_xticklabels([f'Class {c}' for c in classes])
        ax.set_yticklabels([f'Class {c}' for c in classes])
        
        # Add text annotations
        for i in range(len(classes)):
            for j in range(len(classes)):
                text = ax.text(j, i, cm[i, j], ha="center", va="center", color="white" if cm[i, j] > cm.max() / 2 else "black")
        
        ax.set_ylabel('True Label', fontsize=12)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_title('Confusion Matrix', fontsize=14, fontweight='bold')
        plt.colorbar(im, ax=ax)
        plt.tight_layout()
        safe_pyplot(fig)
        
        st.markdown("---")
        
        # Per-Class Metrics
        st.subheader("📈 Per-Class Metrics")
        
        class_metrics = []
        for cls in model.classes_:
            mask = (y_true == cls)
            class_acc = accuracy_score(y_true[mask], y_pred[mask]) if mask.sum() > 0 else 0
            class_prec = precision_score(y_true, y_pred, labels=[cls], average='macro', zero_division=0)
            class_rec = recall_score(y_true, y_pred, labels=[cls], average='macro', zero_division=0)
            class_f1 = f1_score(y_true, y_pred, labels=[cls], average='macro', zero_division=0)
            
            class_metrics.append({
                'Class': f'{get_category_label(cls)}',
                'Samples': mask.sum(),
                'Accuracy': f'{class_acc:.4f}',
                'Precision': f'{class_prec:.4f}',
                'Recall': f'{class_rec:.4f}',
                'F1-Score': f'{class_f1:.4f}'
            })
        
        metrics_df = pd.DataFrame(class_metrics)
        st.dataframe(metrics_df, width='stretch')
        
        st.markdown("---")
        
        # Classification Report
        st.subheader("📋 Classification Report")
        report = classification_report(y_true, y_pred, output_dict=True, zero_division=0)
        report_text = classification_report(y_true, y_pred, zero_division=0)
        st.code(report_text, language='text')

elif page == "📋 Prediction History":
    st.title("📋 Prediction History")
    st.markdown("---")
    
    # Initialize session state for prediction history
    if 'prediction_history' not in st.session_state:
        st.session_state.prediction_history = []
    
    if not st.session_state.prediction_history:
        st.info("No predictions yet. Make some predictions to see them here!")
    else:
        st.subheader(f"📊 Recent Predictions ({len(st.session_state.prediction_history)} total)")
        
        # Display history as dataframe
        history_df = pd.DataFrame(st.session_state.prediction_history)
        st.dataframe(history_df, width='stretch')
        
        st.markdown("---")
        
        # Summary statistics
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Predictions", len(st.session_state.prediction_history))
        with col2:
            avg_confidence = history_df['Confidence'].mean() * 100
            st.metric("Avg Confidence", f"{avg_confidence:.2f}%")
        with col3:
            most_common = history_df['Predicted_Category'].mode()[0] if len(history_df) > 0 else "N/A"
            st.metric("Most Common Class", most_common)
        
        st.markdown("---")
        
        # Export history
        st.subheader("💾 Export History")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            csv = history_df.to_csv(index=False)
            st.download_button(
                label="📥 Download as CSV",
                data=csv,
                file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
                mime="text/csv"
            )
        
        with col2:
            json_data = history_df.to_json(orient='records', indent=2)
            st.download_button(
                label="📥 Download as JSON",
                data=json_data,
                file_name=f"prediction_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json",
                mime="application/json"
            )
        
        with col3:
            if st.button("🗑️ Clear History", use_container_width=True):
                st.session_state.prediction_history = []
                st.rerun()

elif page == "🔬 Cluster Analysis":
    st.title("🔬 Customer Cluster Analysis & Insights")
    st.markdown("---")
    
    st.info("""
    This analysis segments bank customers into 4 distinct clusters based on their transaction behavior, 
    profession, and account characteristics. Each cluster represents a unique customer segment with different 
    financial patterns and risk profiles.
    """)
    
    # Cluster Selection
    col1, col2 = st.columns([3, 1])
    with col1:
        cluster_names = [f"{CLUSTER_PROFILES[i]['name']}" for i in range(4)]
        selected_cluster = st.selectbox("Select Cluster to View Details", cluster_names)
        cluster_id = cluster_names.index(selected_cluster)
    
    st.markdown("---")
    
    cluster_data = CLUSTER_PROFILES[cluster_id]
    
    # Cluster Summary Metrics
    st.subheader("📊 Cluster Summary Metrics")
    
    col1, col2, col3, col4, col5 = st.columns(5)
    with col1:
        st.metric("Cluster Size", f"{cluster_data['size']:,} customers")
    with col2:
        st.metric("Avg Balance", f"${cluster_data['avg_balance']:,}")
    with col3:
        st.metric("Avg Age", f"{cluster_data['avg_age']:.1f} years")
    with col4:
        st.metric("Primary Channel", cluster_data['channel'])
    with col5:
        risk_color = "🔴" if "HIGH" in cluster_data['risk_level'] else "🟡" if "Medium" in cluster_data['risk_level'] else "🟢"
        st.metric("Risk Level", f"{risk_color} {cluster_data['risk_level']}")
    
    st.markdown("---")
    
    # Detailed Information
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.subheader("🔹 Key Characteristics")
        for char in cluster_data['characteristics']:
            st.write(f"• {char}")
        
        st.subheader("💼 Dominant Profession")
        st.write(f"**{cluster_data['professions']}**")
    
    with col2:
        st.subheader("📈 Profile")
        profile_info = f"""
        | Metric | Value |
        |--------|-------|
        | Avg Transaction | ${cluster_data['avg_transaction']:,.0f} |
        | Avg Balance | ${cluster_data['avg_balance']:,} |
        | Primary Channel | {cluster_data['channel']} |
        | Business Value | {cluster_data['business_value']} |
        | Character | {cluster_data['character']} |
        | Fraud Risk | {cluster_data['risk_level']} |
        """
        st.markdown(profile_info)
    
    st.markdown("---")
    
    # Business Strategy
    st.subheader("🎯 Business Strategy & Product Focus")
    
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.write("**Recommended Products:**")
        for product in cluster_data['business_focus']:
            st.write(f"✓ {product}")
    
    with col2:
        st.write("**Security Measures:**")
        for security in cluster_data['security_measures']:
            st.write(f"🔒 {security}")
    
    st.markdown("---")
    
    # Risk Assessment
    st.subheader("⚠️ Risk Assessment")
    
    if cluster_id == 2:  # Cluster 3 - High Risk
        st.error("""
        **🚨 HIGH FRAUD RISK CLUSTER**
        
        This cluster shows characteristics of high fraud vulnerability:
        - Heavy reliance on online channels
        - Low balance with frequent transactions
        - Potential for credential compromise
        - Anomalous login patterns possible
        
        **Mitigation Strategy:**
        - Real-time fraud detection system (ML-based)
        - Mandatory multi-factor authentication
        - Device fingerprinting and behavioral analytics
        - Transaction velocity monitoring
        - Immediate alert mechanisms
        """)
    elif cluster_id == 1 or cluster_id == 3:  # Cluster 2 and 4 - High Value
        st.success("""
        **💎 HIGH-VALUE CUSTOMER SEGMENT**
        
        This cluster represents premium customers with:
        - Large account balances
        - Stable transaction patterns
        - High business value potential
        
        **Priority Strategy:**
        - Premium banking services
        - Dedicated relationship manager
        - Wealth management focus
        - Exclusive product offerings
        """)
    else:  # Cluster 1 - Conservative
        st.warning("""
        **💼 CONSERVATIVE CUSTOMER SEGMENT**
        
        This cluster represents stable but conservative customers with:
        - Moderate account balances
        - Routine transaction patterns
        - Traditional banking preference (ATM)
        
        **Engagement Strategy:**
        - Focus on security and stability
        - Pension and savings products
        - Educational outreach
        - Gradual digital transformation
        """)
    
    st.markdown("---")
    
    # Comparison with other clusters
    st.subheader("📊 Cluster Comparison Matrix")
    
    comparison_data = {
        'Cluster': [CLUSTER_PROFILES[i]['name'].split(':')[1].strip() for i in range(4)],
        'Size': [CLUSTER_PROFILES[i]['size'] for i in range(4)],
        'Avg Balance': [f"${CLUSTER_PROFILES[i]['avg_balance']:,}" for i in range(4)],
        'Risk Level': [CLUSTER_PROFILES[i]['risk_level'] for i in range(4)],
        'Business Value': [CLUSTER_PROFILES[i]['business_value'] for i in range(4)],
        'Primary Channel': [CLUSTER_PROFILES[i]['channel'] for i in range(4)]
    }
    
    comparison_df = pd.DataFrame(comparison_data)
    st.dataframe(comparison_df, width='stretch')
    
    st.markdown("---")
    
    # Visualization
    st.subheader("📈 Cluster Size Distribution")
    
    sizes = [CLUSTER_PROFILES[i]['size'] for i in range(4)]
    labels = [CLUSTER_PROFILES[i]['name'].split(':')[1].strip() for i in range(4)]
    colors = ['#8b4789', '#3498db', '#2ecc71', '#f39c12']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    wedges, texts, autotexts = ax.pie(sizes, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
    ax.set_title('Customer Distribution Across Clusters', fontsize=14, fontweight='bold')
    
    for autotext in autotexts:
        autotext.set_color('white')
        autotext.set_fontsize(10)
        autotext.set_weight('bold')
    
    plt.tight_layout()
    safe_pyplot(fig)
    
    st.markdown("---")
    
    # Balance Distribution
    st.subheader("💰 Average Balance by Cluster")
    
    balances = [CLUSTER_PROFILES[i]['avg_balance'] for i in range(4)]
    cluster_labels = [CLUSTER_PROFILES[i]['name'].split(':')[0] for i in range(4)]
    
    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(cluster_labels, balances, color=colors)
    ax.set_ylabel('Average Balance ($)', fontsize=12)
    ax.set_title('Average Account Balance by Cluster', fontsize=14, fontweight='bold')
    
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'${int(height):,}',
                ha='center', va='bottom', fontsize=10)
    
    plt.xticks(rotation=0)
    plt.tight_layout()
    safe_pyplot(fig)

# Footer
st.markdown("---")
st.markdown(
    """
    <div style='text-align: center'>
        <p>🏦 Bank Transaction Classification System | Powered by Streamlit & Random Forest</p>
        <small>© 2025 Richal Fajril | Machine Learning Classification Model</small>
    </div>
    """,
    unsafe_allow_html=True
)
