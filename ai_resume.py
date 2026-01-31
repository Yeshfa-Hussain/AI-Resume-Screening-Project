import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.preprocessing import StandardScaler 
from sklearn.impute import SimpleImputer



# # Theme
# st.markdown("""
# <style>
# /* Tab colors */
# .css-1offfwp button[data-baseweb="tab"] {
#     background-color: #d1c4e9; /* light purple */
#     color: primaryColor ;
#     font-weight: bold;
#     border-radius: 10px 10px 0 0;
#     margin-right: 5px;
# }

# .css-1offfwp button[data-baseweb="tab"]:hover {
#     background-color: #f48fb1; /* pink on hover */
#     color: white;
# }

# .css-1offfwp button[data-baseweb="tab"][aria-selected="true"] {
#     background-color: #81d4fa; /* blue for selected tab */
#     color: white;
# }

# /* Right sidebar background */
# [data-testid="stSidebar"] {
#     background-color: #ede7f6; /* light purple */
#     color: #000;
# }
# </style>
# """, unsafe_allow_html=True)

st.set_page_config(
    page_title="AI Resume Screening",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("AI Resume Analysis System📄🤖")
file = st.sidebar.file_uploader("Upload CSV file", type=["csv"])

if file is not None:
    df = pd.read_csv(file)
    

    # -------------------------------
    #Create top tabs 
    # -------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(["Data Cleaning and Handling", "Data Visualization", " Model Training", "Prediction"])

    with tab1:
        st.header("🗃️Dataset Cleaning and Handling")
        st.write("")
        st.subheader("📄 Dataset Preview")
        st.dataframe(df.head())
        st.divider()

        # ------------------------
        # Dataset Summary
         # ------------------------
        st.subheader("📌 Dataset Summary")

        col1, col2, col3 = st.columns(3)
        col1.metric("Rows", df.shape[0])
        col2.metric("Columns", df.shape[1])
        col3.metric("Missing Values", df.isnull().sum().sum())
        st.divider()

        st.subheader("📊 Statistical Summary")
        st.dataframe(df.describe())
        st.divider()
        


        #--------------------------
        # Handling Missing Values
        #---------------------------
        st.subheader("🧹Quick Data Cleaning")
        # Missing values
        missing = df.isnull().sum()
        if missing.sum() > 0:
            st.warning(f"Missing values found: {missing.sum()}")
        if st.button("Fill missing with median/mode"):
            # Fill numeric with median, categorical with mode
            for col in df.columns:
                if df[col].dtype in ['int64', 'float64']:
                    df[col].fillna("None", inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0] if not df[col].mode().empty else "Unknown", inplace=True)
            st.success("Missing values filled!")
        else:
            st.success("✅ No missing values")
    
        # Duplicates
        dupes = df.duplicated().sum()
        if dupes > 0:
            st.warning(f"Duplicates: {dupes}")
            if st.button("Remove duplicates"):
                df.drop_duplicates(inplace=True)
                st.success("Duplicates removed!")
    
        #Save
        if st.button("💾 Save cleaned data"):
            st.session_state.df = df
            st.success("Data cleaned and saved!")

        st.divider()

        #-----------------
        #Handling Outliers
        #-----------------
        st.header("📊 Outlier Handling")
    
    # Select numerical column
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    if num_cols:
        col = st.selectbox("Select column for outlier detection:", num_cols)
        
        if col:
            # Calculate bounds
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            lower = Q1 - 1.5 * IQR
            upper = Q3 + 1.5 * IQR
            
            # Find outliers
            outliers = df[(df[col] < lower) | (df[col] > upper)]
            outlier_count = len(outliers)
            
            st.write(f"**{col}** outliers: {outlier_count}")
            
            if outlier_count > 0:
                if st.button(f"🔧 Cap outliers in {col}"):
                    df[col] = np.clip(df[col], lower, upper)
                    st.success(f"Capped {outlier_count} outliers!")
                    
                if st.button(f"🗑️ Remove outlier rows"):
                    df = df[(df[col] >= lower) & (df[col] <= upper)]
                    st.success(f"Removed {outlier_count} outlier rows!")
            else:
                st.success("✅ No outliers found")
                
        # Save
        if st.button("💾 Save changes"):
            st.session_state.df = df
            st.success("Outliers handled!")


        st.divider()


    with tab2:
        st.header("📊 Basic Analysis")
        st.subheader("Shortlisted / Non-Shortlisted")
        # ------------------------
        # Numeric Columns
        # ------------------------
        numeric_cols = df.select_dtypes(include=["int64", "float64"]).columns.tolist()

        if len(numeric_cols) == 0:
            st.warning("No numeric columns found.")
        else:
            # ------------------------
            # UNIVARIATE ANALYSIS
            # ------------------------
            if 'Recruiter Decision' in df.columns:
                counts = df['Recruiter Decision'].value_counts()
                fig, ax = plt.subplots(figsize=(3, 3))
                ax.pie(
                    counts.values,
                    labels=counts.index,
                    autopct="%1.1f%%",
                    explode=[0.1]*len(counts),
                    shadow=True,
                    colors=['purple', 'pink', 'blue'][:len(counts)]
            )
            ax.axis('equal')
            st.pyplot(fig)



            st.subheader("Dataset Variables")
    
            # Get variable types
            num_cols = df.select_dtypes(include=['int', 'float']).columns.tolist()
            cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    
            # Show in two columns
            col1, col2 = st.columns(2)
    
            with col1:
                st.write("**🔢 Numerical:**")
                for col in num_cols:
                    st.write(f"- {col}")
    
            with col2:
                st.write("**📝 Categorical:**")
                for col in cat_cols:
                    st.write(f"- {col}")
    
            # Count
            st.write(f"**Total:** {len(num_cols)} numerical, {len(cat_cols)} categorical")




            st.subheader("Visual Feature Insights")
    
             # Select feature
            feature = st.selectbox("Pick a feature:", df.columns)
    
            if feature:
            # Create two columns for visual and insight
                viz_col, insight_col = st.columns(2)
        
                with viz_col:
                # Plot based on data type
                    if pd.api.types.is_numeric_dtype(df[feature]):
                        # Histogram for numerical
                        fig, ax = plt.subplots()
                        ax.hist(df[feature].dropna(), bins=20, color='purple', edgecolor='black')
                        ax.set_xlabel(feature)
                        ax.set_ylabel('Count')
                        ax.set_title(f'Distribution of {feature}')
                        st.pyplot(fig)
                    else:
                        # Bar chart for categorical (top 10)
                        top_10 = df[feature].value_counts().head(10)
                        fig, ax = plt.subplots()
                        ax.bar(top_10.index, top_10.values, color='pink')
                        ax.set_xlabel(feature)
                        ax.set_ylabel('Count')
                        ax.set_title(f'Top 10 values in {feature}')
                        plt.xticks(rotation=45)
                        st.pyplot(fig)
        
                with insight_col:
                    st.write("**📌 Key Insight:**")
            
                    if pd.api.types.is_numeric_dtype(df[feature]):
                        # Numerical insights
                        mean_val = df[feature].mean()
                        std_val = df[feature].std()
                
                        if std_val < mean_val * 0.1:
                            st.write("✅ **Tight distribution** - Values are very consistent")
                        elif std_val < mean_val * 0.3:
                            st.write("📊 **Moderate spread** - Some variation exists")
                        else:
                            st.write("⚠️ **Wide spread** - High variability in values")
                
                        # Check skew
                        if df[feature].skew() > 1:
                            st.write("↗️ **Right-skewed** - Most values are low, few high")
                        elif df[feature].skew() < -1:
                            st.write("↙️ **Left-skewed** - Most values are high, few low")
                        else:
                            st.write("⚖️ **Balanced distribution**")
                    
            else:
                # Categorical insights
                unique_count = df[feature].nunique()
                top_val = df[feature].value_counts().iloc[0]
                top_percent = (top_val / len(df)) * 100
                
                if unique_count == 2:
                    st.write("✅ **Binary feature** - Good for yes/no analysis")
                elif unique_count < 10:
                    st.write("📋 **Few categories** - Easy to analyze")
                else:
                    st.write("🗂️ **Many categories** - May need grouping")
                
                if top_percent > 50:
                    st.write(f"🏆 **Dominant value** - '{df[feature].value_counts().index[0]}' covers {top_percent:.1f}%")
                elif top_percent > 30:
                    st.write(f"⭐ **Common value** - '{df[feature].value_counts().index[0]}' is {top_percent:.1f}%")
                else:
                    st.write("🌈 **Diverse values** - No single dominant category")
    
            # Quick stats below
            st.write("---")
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Unique", df[feature].nunique())
            with col2:
                if pd.api.types.is_numeric_dtype(df[feature]):
                    st.metric("Average", f"{df[feature].mean():.1f}")
                else:
                    mode_val = df[feature].mode()[0] if not df[feature].mode().empty else "N/A"
                    st.write(f"**Mode:** {mode_val}")
            with col3:
                st.metric("Missing", f"{df[feature].isnull().sum()}")


    with tab3:
        st.header("⚙️ Data Preparation")
    
        # 1. One-Hot Encoding (for categorical)
        st.subheader("1. One-Hot Encoding")
    
        # Show categorical columns
        cat_cols = df.select_dtypes(include=['object']).columns.tolist()
    
        if cat_cols:
            cols_to_encode = st.multiselect(
                "Select categorical columns to encode:",
                cat_cols
            )
        
            if cols_to_encode:
                # Apply one-hot encoding
                df_encoded = pd.get_dummies(df, columns=cols_to_encode, drop_first=True)
                st.success(f"Encoded {len(cols_to_encode)} columns")
            
                # Show sample
                st.write("**Encoded columns sample:**")
                new_cat_cols = [col for col in df_encoded.columns if any(x in col for x in cols_to_encode)]
                st.dataframe(df_encoded[new_cat_cols[:5]].head(), use_container_width=True)
            
                df = df_encoded
        else:
            st.info("No categorical columns found")
    
        # 2. Feature Scaling (for numerical)
        st.subheader("2. Feature Scaling")
    
        # Show numerical columns
        num_cols = df.select_dtypes(include=['float64', 'int64']).columns.tolist()
    
        if num_cols:
            cols_to_scale = st.multiselect(
            "Select numerical columns to scale:",
            num_cols
        )
        
            if cols_to_scale:
                # Apply scaling
                scaler = StandardScaler()
                df_scaled = df.copy()
                df_scaled[cols_to_scale] = scaler.fit_transform(df[cols_to_scale])
                st.success(f"Scaled {len(cols_to_scale)} columns")
            
                # Show before/after
                col1, col2 = st.columns(2)
                with col1:
                    st.write("**Before scaling:**")
                    st.dataframe(df[cols_to_scale].describe(), use_container_width=True)
                with col2:
                    st.write("**After scaling:**")
                    st.dataframe(df_scaled[cols_to_scale].describe(), use_container_width=True)
            
                df = df_scaled
    
        # 3. Save prepared data
        st.subheader("3. Save Prepared Data")
    
        if st.button("💾 Save for Model Training"):
            st.session_state.df_prepared = df
            st.success("Data prepared and saved!")
            st.write(f"**New shape:** {df.shape}")
        
            # Show final columns
            st.write("**First 10 columns:**")
            st.write(list(df.columns[:10]))
        
            # Download option
            csv = df.to_csv(index=False)
            st.download_button(
                label="📥 Download Prepared Data",
                data=csv,
                file_name="prepared_data.csv",
                mime="text/csv"
            )

# -----------------------------------
#           model training
# -----------------------------------

        st.title("🤖 Train & Compare 5 Models")
    
    # 1. Prepare target
    if 'Recruiter Decision' in df.columns:
        target_col = 'Recruiter Decision'
    else:
        target_col = st.selectbox("Select target column:", df.columns)
    
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # Encode target if needed
    if y.dtype == 'object':
        le = LabelEncoder()
        y = le.fit_transform(y)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    st.write(f"**Train:** {X_train.shape[0]} samples | **Test:** {X_test.shape[0]} samples")
    
    # 2. Initialize 5 models
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000),
        'Decision Tree': DecisionTreeClassifier(),
        'Random Forest': RandomForestClassifier(),
        'SVM': SVC(probability=True),
        'KNN': KNeighborsClassifier()
    }
    
    # 3. Train all models
    if st.button("🚀 Train All 5 Models"):
        results = []
        trained_models = {}
        
        for name, model in models.items():
            st.write(f"Training {name}...")
            
            # Train
            model.fit(X_train, y_train)
            trained_models[name] = model
            
            # Predict
            y_pred = model.predict(X_test)
            
            # Calculate metrics
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
            rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
            f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
            
            results.append({
                'Model': name,
                'Accuracy': f"{acc:.3f}",
                'Precision': f"{prec:.3f}",
                'Recall': f"{rec:.3f}",
                'F1-Score': f"{f1:.3f}"
            })
        
        # Save results
        st.session_state.results = pd.DataFrame(results)
        st.session_state.models = trained_models
        st.session_state.X_test = X_test
        st.session_state.y_test = y_test
        
        # Show comparison table
        st.subheader("📊 Model Comparison")
        st.dataframe(st.session_state.results, use_container_width=True)
        
        # Find best model
        best_row = st.session_state.results.loc[st.session_state.results['Accuracy'].astype(float).idxmax()]
        st.success(f"🏆 **Best Model:** {best_row['Model']} (Accuracy: {best_row['Accuracy']})")
        
        # Show accuracy bar chart
        st.subheader("📈 Accuracy Comparison")
        fig, ax = plt.subplots(figsize=(10, 5))
        ax.bar(st.session_state.results['Model'], st.session_state.results['Accuracy'].astype(float), 
               color=['purple', 'pink', 'blue', 'green', 'orange'])
        ax.set_ylabel('Accuracy')
        ax.set_title('Model Accuracy Comparison')
        plt.xticks(rotation=45)
        st.pyplot(fig)
        
        # Show all metrics comparison
        st.subheader("📊 All Metrics Comparison")
        metrics_df = st.session_state.results.set_index('Model')
        metrics_df = metrics_df.astype(float)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        metrics_df.plot(kind='bar', ax=ax)
        ax.set_ylabel('Score')
        ax.set_title('All Model Metrics')
        ax.legend(loc='lower right')
        plt.xticks(rotation=45)
        st.pyplot(fig)
    
    # 4. Show confusion matrices for each model
    if 'models' in st.session_state:
        st.header("🎯 Confusion Matrices")
        
        # Let user select model to view confusion matrix
        selected_model = st.selectbox("Select model to view confusion matrix:", list(st.session_state.models.keys()))
        
        if selected_model:
            model = st.session_state.models[selected_model]
            y_pred = model.predict(st.session_state.X_test)
            
            # Confusion Matrix
            cm = confusion_matrix(st.session_state.y_test, y_pred)
            
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
            ax.set_xlabel('Predicted')
            ax.set_ylabel('Actual')
            ax.set_title(f'Confusion Matrix - {selected_model}')
            st.pyplot(fig)
            
            # Classification Report
            st.subheader(f"Classification Report - {selected_model}")
            report = classification_report(st.session_state.y_test, y_pred, target_names=['Reject', 'Hire'] if 'le' not in locals() else le.classes_)
            st.text(report)
    
    # 5. Show feature importance for tree-based models
    if 'models' in st.session_state and 'Random Forest' in st.session_state.models:
        st.header("🔍 Feature Importance")
        
        # Random Forest feature importance
        rf_model = st.session_state.models['Random Forest']
        feature_importance = pd.DataFrame({
            'Feature': X.columns,
            'Importance': rf_model.feature_importances_
        }).sort_values('Importance', ascending=False).head(10)
        
        st.subheader("Top 10 Important Features (Random Forest)")
        st.dataframe(feature_importance, use_container_width=True)
        
        # Plot feature importance
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.barh(feature_importance['Feature'], feature_importance['Importance'], color='purple')
        ax.set_xlabel('Importance')
        ax.set_title('Top 10 Feature Importance')
        st.pyplot(fig)


    with tab4:
        st.header("🎯 Make Predictions")

if 'models' in st.session_state:
    # 1. Select model
    st.subheader("1. Choose Model")
    model_names = list(st.session_state.models.keys())
    selected_model = st.selectbox("Pick a model:", model_names)
    
    if selected_model:
        model = st.session_state.models[selected_model]
        
        # 2. Get example values
        if 'df_prepared' in st.session_state:
            df = st.session_state.df_prepared
            
            # Find target column
            target_cols = [col for col in df.columns if 'decision' in col.lower()]
            if target_cols:
                feature_cols = [col for col in df.columns if col not in target_cols]
            else:
                feature_cols = df.columns.tolist()
            
            st.subheader("2. Enter Values")
            
            # Simple input for key features
            input_data = {}
            
            # Show 5-6 important features
            key_features = feature_cols[:6]  # First 6 features
            
            for feature in key_features:
                if df[feature].dtype in ['int64', 'float64']:
                    # Numerical input
                    avg = float(df[feature].mean())
                    input_data[feature] = st.number_input(
                        f"{feature}:",
                        value=avg
                    )
                else:
                    # Categorical input (0 or 1 for one-hot)
                    input_data[feature] = st.number_input(
                        f"{feature}:",
                        value=0.0,
                        min_value=0.0,
                        max_value=1.0
                    )
            
            # 3. Predict button
            if st.button("🔮 Predict Hiring"):
                # Create input
                input_df = pd.DataFrame([input_data])
                
                # Fill missing columns with 0
                for col in feature_cols:
                    if col not in input_df.columns:
                        input_df[col] = 0
                
                # Make prediction
                prediction = model.predict(input_df)[0]
                
                # Show result
                if prediction == 1:
                    st.success("✅ Predicted: HIRE")
                else:
                    st.error("❌ Predicted: REJECT")
                
                # Show confidence if available
                if hasattr(model, 'predict_proba'):
                    proba = model.predict_proba(input_df)[0]
                    st.write(f"Confidence: {max(proba)*100:.1f}%")
        
        else:
            st.info("No data found for example values")
