# frontend.py
import streamlit as st
import requests
import json
import numpy as np

# Backend URL
BACKEND_URL = "http://localhost:5000"

# Page configuration
st.set_page_config(
    page_title="Perceptron from Scratch",
    page_icon="🧠",
    layout="wide"
)

# Title and description
st.title("🧠 Single Layer Perceptron - From Scratch")
st.markdown("""
This app demonstrates a **Single Layer Perceptron** built from scratch without any ML frameworks.
- **Single Neuron**: A basic building block
- **Layer with 3 Neurons**: Multiple neurons working in parallel

The backend uses **Flask** and the frontend uses **Streamlit**.
""")

# Sidebar for navigation
st.sidebar.title("Navigation")
option = st.sidebar.selectbox(
    "Choose what to explore:",
    ["🏠 Home", "🧬 Single Neuron", "🔗 Layer with 3 Neurons"]
)

# Function to check backend connection
def check_backend():
    try:
        response = requests.get(BACKEND_URL)
        return response.status_code == 200
    except:
        return False

# Check backend connection
if not check_backend():
    st.error("⚠️ Cannot connect to backend. Make sure Flask server is running on port 5000!")
    st.stop()

# HOME PAGE
if option == "🏠 Home":
    st.header("Welcome to the Perceptron Demo!")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📚 What is a Perceptron?")
        st.markdown("""
        A **perceptron** is the simplest type of artificial neural network:
        
        **Mathematical Formula:**
        ```
        output = activation(∑(weight_i × input_i) + bias)
        ```
        
        **Components:**
        - **Inputs (x)**: Features fed into the neuron
        - **Weights (w)**: Strength of connections
        - **Bias (b)**: Threshold value
        - **Weighted Sum**: ∑(w × x) + b
        - **Activation**: Step function (output 1 if sum ≥ 0, else 0)
        """)
        
        st.info("""
        **Note:** This implementation uses the **step activation function** 
        for binary classification (outputs 0 or 1).
        """)
    
    with col2:
        st.subheader("🎯 What can you do here?")
        st.markdown("""
        **Single Neuron:**
        - Create a neuron with random weights
        - Test forward propagation
        - Train the neuron on custom data
        - See how weights update during training
        
        **Layer with 3 Neurons:**
        - Create a layer with multiple neurons
        - See how each neuron produces different outputs
        - Train all neurons simultaneously
        - Compare different learning behaviors
        """)
        
        st.code("""
# Example: Single Neuron
inputs = [0.5, 0.3]  # 2 input features
weights = [0.2, -0.1]  # Random initial weights
bias = 0.1

# Weighted sum
sum = 0.5*0.2 + 0.3*(-0.1) + 0.1 = 0.1 + (-0.03) + 0.1 = 0.17

# Activation (step function)
output = 1 if sum >= 0 else 0  # Output: 1
        """)

# SINGLE NEURON PAGE
elif option == "🧬 Single Neuron":
    st.header("Single Neuron")
    st.markdown("Explore how a single neuron processes and learns from data.")
    
    # Sidebar controls for neuron
    with st.sidebar:
        st.subheader("⚙️ Neuron Configuration")
        num_inputs = st.number_input("Number of inputs", min_value=1, max_value=5, value=2, step=1)
        
        if st.button("🔄 Create New Neuron"):
            response = requests.get(f"{BACKEND_URL}/create_single_neuron/{num_inputs}")
            if response.status_code == 200:
                st.session_state['neuron_created'] = True
                st.session_state['neuron_data'] = response.json()
                st.success(f"✅ Created neuron with {num_inputs} inputs!")
    
    # Main area tabs
    tab1, tab2, tab3 = st.tabs(["📊 Neuron State", "🚀 Forward Pass", "🎓 Training"])
    
    with tab1:
        st.subheader("Current Neuron State")
        
        if 'neuron_created' in st.session_state and st.session_state['neuron_created']:
            data = st.session_state['neuron_data']
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.metric("Number of Inputs", num_inputs)
                st.metric("Bias", f"{data['initial_bias']:.4f}")
            
            with col2:
                st.write("**Weights:**")
                for i, w in enumerate(data['initial_weights']):
                    st.metric(f"w{i+1}", f"{w:.4f}")
            
            st.info("These are randomly initialized weights and bias. They'll update during training!")
        else:
            st.warning("⚠️ Create a neuron first using the sidebar!")
    
    with tab2:
        st.subheader("Forward Pass - Test the Neuron")
        
        if 'neuron_created' in st.session_state and st.session_state['neuron_created']:
            st.markdown("Enter input values to see how the neuron responds:")
            
            # Create input fields based on number of inputs
            inputs = []
            cols = st.columns(num_inputs)
            for i in range(num_inputs):
                with cols[i]:
                    val = st.number_input(f"x{i+1}", value=0.5, key=f"forward_input_{i}")
                    inputs.append(val)
            
            if st.button("🚀 Compute Output", key="forward_btn"):
                response = requests.post(
                    f"{BACKEND_URL}/single_neuron_forward",
                    json={"inputs": inputs}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    # Display computation steps
                    st.write("### Computation Steps:")
                    
                    col1, col2, col3 = st.columns(3)
                    
                    with col1:
                        st.write("**Inputs:**")
                        for i, (inp, w) in enumerate(zip(result['inputs'], result['weights'])):
                            st.write(f"x{i+1} = {inp:.2f}, w{i+1} = {w:.4f}")
                    
                    with col2:
                        st.write("**Weighted Sum:**")
                        st.latex(f"∑(w × x) = {result['weighted_sum']:.4f}")
                        st.write(f"**Bias:** {result['bias']:.4f}")
                        st.latex(f"Total = {result['weighted_sum']:.4f} + {result['bias']:.4f} = {result['total_before_activation']:.4f}")
                    
                    with col3:
                        st.write("**Activation:**")
                        st.latex(f"f(x) = {'1' if result['total_before_activation'] >= 0 else '0'}")
                        st.metric("Output", result['output'])
                    
                    # Visual representation
                    st.progress(result['output'], text="Neuron Firing" if result['output'] == 1 else "Neuron Silent")
                else:
                    st.error(f"Error: {response.json().get('error', 'Unknown error')}")
        else:
            st.warning("⚠️ Create a neuron first using the sidebar!")
    
    with tab3:
        st.subheader("Training - Teach the Neuron")
        
        if 'neuron_created' in st.session_state and st.session_state['neuron_created']:
            st.markdown("Provide training data to update the neuron's weights:")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Input Values:**")
                train_inputs = []
                cols = st.columns(num_inputs)
                for i in range(num_inputs):
                    with cols[i]:
                        val = st.number_input(f"x{i+1}", value=0.5, key=f"train_input_{i}")
                        train_inputs.append(val)
            
            with col2:
                st.write("**Target:**")
                target = st.selectbox("Desired output", [0, 1], index=1)
                learning_rate = st.slider("Learning Rate", 0.01, 1.0, 0.1, 0.01)
            
            if st.button("🎓 Train Neuron", key="train_btn"):
                response = requests.post(
                    f"{BACKEND_URL}/train_single_neuron",
                    json={
                        "inputs": train_inputs,
                        "target": target,
                        "learning_rate": learning_rate
                    }
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.write("### Training Results:")
                    
                    # Before and after comparison
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Before Training:**")
                        st.write(f"Weights: {[f'{w:.4f}' for w in result['before_training']['weights']]}")
                        st.write(f"Bias: {result['before_training']['bias']:.4f}")
                        st.write(f"Output: {result['before_training']['output']}")
                    
                    with col2:
                        st.write("**After Training:**")
                        st.write(f"Weights: {[f'{w:.4f}' for w in result['after_training']['weights']]}")
                        st.write(f"Bias: {result['after_training']['bias']:.4f}")
                        st.write(f"Output: {result['after_training']['output']}")
                    
                    # Weight update visualization
                    st.write("**Weight Updates:**")
                    old_w = result['before_training']['weights']
                    new_w = result['after_training']['weights']
                    
                    for i, (old, new) in enumerate(zip(old_w, new_w)):
                        delta = new - old
                        color = "green" if delta > 0 else "red" if delta < 0 else "blue"
                        st.markdown(f"w{i+1}: {old:.4f} → {new:.4f} (<span style='color:{color}'>Δ = {delta:+.4f}</span>)", unsafe_allow_html=True)
                    
                    st.write(f"**Bias Update:** {result['before_training']['bias']:.4f} → {result['after_training']['bias']:.4f} (Δ = {result['after_training']['bias'] - result['before_training']['bias']:+.4f})")
                    
                    if result['error'] == 0:
                        st.success("✅ Perfect! No error, no update needed!")
                    else:
                        st.info(f"Error was {result['error']}, weights updated!")
                else:
                    st.error(f"Error: {response.json().get('error', 'Unknown error')}")
        else:
            st.warning("⚠️ Create a neuron first using the sidebar!")

# LAYER PAGE
elif option == "🔗 Layer with 3 Neurons":
    st.header("Layer with 3 Neurons")
    st.markdown("Explore how multiple neurons work together in a layer.")
    
    # Sidebar controls for layer
    with st.sidebar:
        st.subheader("⚙️ Layer Configuration")
        num_neurons = 3  # Fixed for this demo
        inputs_per_neuron = st.number_input("Inputs per neuron", min_value=1, max_value=5, value=2, step=1)
        
        if st.button("🔄 Create New Layer"):
            response = requests.get(f"{BACKEND_URL}/create_layer/{num_neurons}/{inputs_per_neuron}")
            if response.status_code == 200:
                st.session_state['layer_created'] = True
                st.session_state['layer_data'] = response.json()
                st.success(f"✅ Created layer with {num_neurons} neurons!")
    
    # Main area tabs
    tab1, tab2, tab3 = st.tabs(["📊 Layer State", "🚀 Forward Pass", "🎓 Training"])
    
    with tab1:
        st.subheader("Current Layer State")
        
        if 'layer_created' in st.session_state and st.session_state['layer_created']:
            data = st.session_state['layer_data']
            
            for neuron in data['neurons']:
                with st.expander(f"Neuron {neuron['neuron_id'] + 1}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Weights:**")
                        for i, w in enumerate(neuron['weights']):
                            st.metric(f"w{i+1}", f"{w:.4f}")
                    with col2:
                        st.metric("Bias", f"{neuron['bias']:.4f}")
        else:
            st.warning("⚠️ Create a layer first using the sidebar!")
    
    with tab2:
        st.subheader("Forward Pass - Test All Neurons")
        
        if 'layer_created' in st.session_state and st.session_state['layer_created']:
            st.markdown("Enter input values (same inputs go to all neurons):")
            
            # Create input fields
            inputs = []
            cols = st.columns(inputs_per_neuron)
            for i in range(inputs_per_neuron):
                with cols[i]:
                    val = st.number_input(f"x{i+1}", value=0.5, key=f"layer_forward_input_{i}")
                    inputs.append(val)
            
            if st.button("🚀 Compute Layer Output", key="layer_forward_btn"):
                response = requests.post(
                    f"{BACKEND_URL}/layer_forward",
                    json={"inputs": inputs}
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.write("### Layer Outputs:")
                    
                    # Create columns for each neuron
                    cols = st.columns(3)
                    for i, col in enumerate(cols):
                        with col:
                            neuron_detail = result['neurons_details'][i]
                            st.write(f"**Neuron {i+1}**")
                            st.write(f"Weighted Sum: {neuron_detail['weighted_sum']:.4f}")
                            st.write(f"Total: {neuron_detail['total_before_activation']:.4f}")
                            st.metric("Output", neuron_detail['output'])
                            
                            # Visual indicator
                            if neuron_detail['output'] == 1:
                                st.success("⚡ Firing!")
                            else:
                                st.error("💤 Silent")
                    
                    # Show all outputs
                    st.write("**All Outputs:**", result['layer_outputs'])
                else:
                    st.error(f"Error: {response.json().get('error', 'Unknown error')}")
        else:
            st.warning("⚠️ Create a layer first using the sidebar!")
    
    with tab3:
        st.subheader("Training - Teach All Neurons")
        
        if 'layer_created' in st.session_state and st.session_state['layer_created']:
            st.markdown("Provide training data for all 3 neurons:")
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Input Values:**")
                train_inputs = []
                cols = st.columns(inputs_per_neuron)
                for i in range(inputs_per_neuron):
                    with cols[i]:
                        val = st.number_input(f"x{i+1}", value=0.5, key=f"layer_train_input_{i}")
                        train_inputs.append(val)
            
            with col2:
                st.write("**Targets for each neuron:**")
                targets = []
                for i in range(3):
                    target = st.selectbox(f"Neuron {i+1} target", [0, 1], index=i%2, key=f"target_{i}")
                    targets.append(target)
                
                learning_rate = st.slider("Learning Rate", 0.01, 1.0, 0.1, 0.01, key="layer_lr")
            
            if st.button("🎓 Train Layer", key="layer_train_btn"):
                response = requests.post(
                    f"{BACKEND_URL}/train_layer",
                    json={
                        "inputs": train_inputs,
                        "targets": targets,
                        "learning_rate": learning_rate
                    }
                )
                
                if response.status_code == 200:
                    result = response.json()
                    
                    st.write("### Training Results:")
                    
                    # Show results for each neuron
                    for neuron_idx in range(3):
                        with st.expander(f"Neuron {neuron_idx + 1} Details"):
                            before = result['before_training'][neuron_idx]
                            after = result['after_training'][neuron_idx]
                            
                            col1, col2 = st.columns(2)
                            
                            with col1:
                                st.write("**Before:**")
                                st.write(f"Weights: {[f'{w:.4f}' for w in before['weights']]}")
                                st.write(f"Bias: {before['bias']:.4f}")
                            
                            with col2:
                                st.write("**After:**")
                                st.write(f"Weights: {[f'{w:.4f}' for w in after['weights']]}")
                                st.write(f"Bias: {after['bias']:.4f}")
                            
                            if result['errors'][neuron_idx] == 0:
                                st.success("✅ No error - neuron already correct!")
                            else:
                                st.info(f"⚠️ Error: {result['errors'][neuron_idx]}")
                else:
                    st.error(f"Error: {response.json().get('error', 'Unknown error')}")
        else:
            st.warning("⚠️ Create a layer first using the sidebar!")

# Footer
st.sidebar.markdown("---")
st.sidebar.markdown("""
**How it works:**
1. Random initialization
2. Forward pass: weighted sum → activation
3. Training: error-based weight update
""")