import plotly.graph_objects as go
import numpy as np
import random

class NeuralNetworkVisualizer:
    """
    Creates beautiful, animated neural network visualizations
    Bio-mech style with colorful neurons and connections
    """
    
    def __init__(self):
        self.colors = [
            '#00ff88', '#ff4444', '#00ccff', '#ffaa00', 
            '#ff00ff', '#00ffff', '#ffff00', '#ff0088',
            '#88ff00', '#0088ff', '#ff8800', '#aa00ff'
        ]
    
    def create_network_diagram(self, architecture, title="Neural Network Architecture", show_data_flow=False):
        """
        Create an interactive neural network diagram
        
        Args:
            architecture: dict with layer info, e.g.,
                {
                    'input': 60,
                    'conv1d': 64,
                    'lstm1': 128,
                    'lstm2': 64,
                    'dense': 32,
                    'output': 1
                }
            title: Title for the diagram
            show_data_flow: If True, animate data flowing through network
        """
        fig = go.Figure()
        
        layers = list(architecture.items())
        num_layers = len(layers)
        
        x_positions = np.linspace(0, 10, num_layers)
        
        all_nodes = []
        layer_positions = []
        
        for layer_idx, (layer_name, num_nodes) in enumerate(layers):
            x_pos = x_positions[layer_idx]
            
            max_display_nodes = min(num_nodes, 12)
            y_positions = np.linspace(0, 10, max_display_nodes)
            
            nodes = []
            for node_idx in range(max_display_nodes):
                y_pos = y_positions[node_idx]
                color = random.choice(self.colors)
                nodes.append({
                    'x': x_pos,
                    'y': y_pos,
                    'color': color,
                    'layer': layer_name,
                    'size': 20 if num_nodes < 50 else 15
                })
            
            layer_positions.append({
                'x': x_pos,
                'nodes': nodes,
                'layer_name': layer_name,
                'total_nodes': num_nodes
            })
            all_nodes.extend(nodes)
        
        for i in range(len(layer_positions) - 1):
            current_layer = layer_positions[i]
            next_layer = layer_positions[i + 1]
            
            for current_node in current_layer['nodes']:
                for next_node in next_layer['nodes']:
                    opacity = 0.3 if show_data_flow else 0.15
                    width = 0.5 if show_data_flow else 0.3
                    
                    color = current_node['color'] if show_data_flow else '#00ff88'
                    
                    fig.add_trace(go.Scatter(
                        x=[current_node['x'], next_node['x']],
                        y=[current_node['y'], next_node['y']],
                        mode='lines',
                        line=dict(
                            color=color,
                            width=width
                        ),
                        opacity=opacity,
                        hoverinfo='skip',
                        showlegend=False
                    ))
        
        for layer_pos in layer_positions:
            x_coords = [node['x'] for node in layer_pos['nodes']]
            y_coords = [node['y'] for node in layer_pos['nodes']]
            colors = [node['color'] for node in layer_pos['nodes']]
            sizes = [node['size'] for node in layer_pos['nodes']]
            
            fig.add_trace(go.Scatter(
                x=x_coords,
                y=y_coords,
                mode='markers',
                marker=dict(
                    size=sizes,
                    color=colors,
                    line=dict(color='white', width=2),
                    opacity=0.9
                ),
                text=[f"{layer_pos['layer_name']}<br>{layer_pos['total_nodes']} units" for _ in layer_pos['nodes']],
                hovertemplate='%{text}<extra></extra>',
                showlegend=False,
                name=layer_pos['layer_name']
            ))
        
        for layer_pos in layer_positions:
            fig.add_annotation(
                x=layer_pos['x'],
                y=-1.5,
                text=f"<b>{layer_pos['layer_name'].upper()}</b><br>{layer_pos['total_nodes']} units",
                showarrow=False,
                font=dict(size=12, color='#00ff88'),
                bgcolor='rgba(0, 0, 0, 0.7)',
                bordercolor='#00ff88',
                borderwidth=2,
                borderpad=4
            )
        
        fig.update_layout(
            title=dict(
                text=title,
                font=dict(size=24, color='#00ff88', family='Arial Black')
            ),
            plot_bgcolor='#0a0a0a',
            paper_bgcolor='#0a0a0a',
            xaxis=dict(
                showgrid=False,
                showticklabels=False,
                zeroline=False,
                range=[-0.5, 10.5]
            ),
            yaxis=dict(
                showgrid=False,
                showticklabels=False,
                zeroline=False,
                range=[-3, 12]
            ),
            height=500,
            margin=dict(l=20, r=20, t=60, b=20),
            hovermode='closest'
        )
        
        return fig
    
    def create_training_animation(self, architecture, epoch=0, total_epochs=50, loss=0.05):
        """
        Create an animated visualization showing training progress
        """
        title = f"🧠 Training Neural Network - Epoch {epoch}/{total_epochs} | Loss: {loss:.4f}"
        
        fig = self.create_network_diagram(architecture, title=title, show_data_flow=(epoch % 2 == 0))
        
        progress_pct = (epoch / total_epochs) * 100
        
        fig.add_annotation(
            x=5,
            y=12,
            text=f"Training Progress: {progress_pct:.1f}%",
            showarrow=False,
            font=dict(size=16, color='#ffaa00'),
            bgcolor='rgba(0, 0, 0, 0.8)',
            bordercolor='#ffaa00',
            borderwidth=2
        )
        
        return fig
    
    def create_prediction_animation(self, architecture, prediction_value=None):
        """
        Create visualization showing prediction/inference
        """
        title = "🔮 Neural Network Prediction"
        if prediction_value:
            title += f" | Predicted: ${prediction_value:.2f}"
        
        fig = self.create_network_diagram(architecture, title=title, show_data_flow=True)
        
        fig.add_annotation(
            x=5,
            y=12,
            text="⚡ Inference Active - Data Flowing Through Network",
            showarrow=False,
            font=dict(size=16, color='#00ccff'),
            bgcolor='rgba(0, 0, 0, 0.8)',
            bordercolor='#00ccff',
            borderwidth=2
        )
        
        return fig
    
    def get_architecture_from_config(self, config):
        """
        Extract architecture info from model config
        """
        model_type = config.get('model_type', 'lstm')
        lookback = config.get('lookback', 60)
        lstm_units_1 = config.get('lstm_units_1', 128)
        lstm_units_2 = config.get('lstm_units_2', 64)
        
        architecture = {
            'Input': lookback,
            'Conv1D': 64,
        }
        
        if model_type == 'lstm':
            architecture['LSTM-1'] = lstm_units_1
            architecture['LSTM-2'] = lstm_units_2
        elif model_type == 'gru':
            architecture['GRU-1'] = lstm_units_1
            architecture['GRU-2'] = lstm_units_2
        else:
            architecture['Bi-LSTM-1'] = lstm_units_1
            architecture['Bi-LSTM-2'] = lstm_units_2
        
        architecture['Dense'] = 32
        architecture['Output'] = 1
        
        return architecture
    
    def create_animated_training_html(self, architecture):
        """
        Create animated HTML/CSS neural network with flashing connections
        Returns HTML string that can be displayed with st.components.v1.html
        """
        layers = list(architecture.items())
        num_layers = len(layers)
        
        html = """
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            body {
                margin: 0;
                padding: 20px;
                background: #0a0a0a;
                font-family: Arial, sans-serif;
                overflow: hidden;
            }
            
            #network-container {
                width: 100%;
                height: 500px;
                position: relative;
                display: flex;
                align-items: center;
                justify-content: space-around;
            }
            
            .layer {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 15px;
                z-index: 10;
            }
            
            .neuron {
                width: 20px;
                height: 20px;
                border-radius: 50%;
                border: 2px solid #ffffff;
                position: relative;
                animation: pulse 2s ease-in-out infinite;
            }
            
            @keyframes pulse {
                0%, 100% {
                    transform: scale(1);
                    opacity: 0.8;
                    box-shadow: 0 0 10px currentColor;
                }
                50% {
                    transform: scale(1.2);
                    opacity: 1;
                    box-shadow: 0 0 25px currentColor;
                }
            }
            
            .layer-label {
                color: #00ff88;
                font-size: 12px;
                font-weight: bold;
                margin-top: 10px;
                text-align: center;
                background: rgba(0, 0, 0, 0.8);
                padding: 5px 10px;
                border: 2px solid #00ff88;
                border-radius: 5px;
            }
            
            svg {
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                z-index: 1;
            }
            
            .connection {
                stroke-width: 1;
                opacity: 0.3;
                animation: flash 3s ease-in-out infinite;
            }
            
            @keyframes flash {
                0%, 100% {
                    opacity: 0.2;
                    stroke-width: 1;
                }
                50% {
                    opacity: 0.8;
                    stroke-width: 2;
                }
            }
            
            .title {
                color: #00ff88;
                font-size: 24px;
                font-weight: bold;
                text-align: center;
                margin-bottom: 20px;
                text-shadow: 0 0 10px #00ff88;
            }
            
            .status {
                color: #00ccff;
                font-size: 16px;
                text-align: center;
                margin-top: 20px;
                padding: 10px;
                background: rgba(0, 0, 0, 0.8);
                border: 2px solid #00ccff;
                border-radius: 5px;
                animation: statusPulse 2s ease-in-out infinite;
            }
            
            @keyframes statusPulse {
                0%, 100% {
                    box-shadow: 0 0 10px #00ccff;
                }
                50% {
                    box-shadow: 0 0 25px #00ccff;
                }
            }
        </style>
        </head>
        <body>
        <div class="title">🧠 Neural Network Training in Progress</div>
        <div id="network-container">
            <svg id="connections"></svg>
        """
        
        colors = self.colors
        layer_data = []
        
        for layer_idx, (layer_name, num_nodes) in enumerate(layers):
            max_display_nodes = min(num_nodes, 10)
            layer_data.append({
                'name': layer_name,
                'num_nodes': num_nodes,
                'display_nodes': max_display_nodes,
                'x_percent': (layer_idx / (num_layers - 1)) * 100 if num_layers > 1 else 50
            })
            
            color = colors[layer_idx % len(colors)]
            delay = layer_idx * 0.2
            
            html += f"""
            <div class="layer" style="flex: 1;">
            """
            
            for node_idx in range(max_display_nodes):
                node_delay = delay + (node_idx * 0.1)
                html += f"""
                <div class="neuron" style="background: {color}; color: {color}; animation-delay: {node_delay}s;"></div>
                """
            
            html += f"""
                <div class="layer-label">{layer_name.upper()}<br>{num_nodes} units</div>
            </div>
            """
        
        html += """
        </div>
        <div class="status">⚡ Neurons activating • Connections forming • Learning patterns</div>
        
        <script>
        """
        
        html += f"""
        const layerData = {str(layer_data).replace("'", '"')};
        const svg = document.getElementById('connections');
        const container = document.getElementById('network-container');
        const colors = {str(self.colors)};
        
        function createConnections() {{
            const layers = document.querySelectorAll('.layer');
            const containerRect = container.getBoundingClientRect();
            
            for (let i = 0; i < layers.length - 1; i++) {{
                const currentLayer = layers[i];
                const nextLayer = layers[i + 1];
                
                const currentNeurons = currentLayer.querySelectorAll('.neuron');
                const nextNeurons = nextLayer.querySelectorAll('.neuron');
                
                currentNeurons.forEach((currentNeuron, idx) => {{
                    nextNeurons.forEach((nextNeuron, jdx) => {{
                        const start = currentNeuron.getBoundingClientRect();
                        const end = nextNeuron.getBoundingClientRect();
                        
                        const x1 = start.left + start.width / 2 - containerRect.left;
                        const y1 = start.top + start.height / 2 - containerRect.top;
                        const x2 = end.left + end.width / 2 - containerRect.left;
                        const y2 = end.top + end.height / 2 - containerRect.top;
                        
                        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
                        line.setAttribute('x1', x1);
                        line.setAttribute('y1', y1);
                        line.setAttribute('x2', x2);
                        line.setAttribute('y2', y2);
                        line.setAttribute('class', 'connection');
                        line.setAttribute('stroke', colors[(i + idx + jdx) % colors.length]);
                        line.style.animationDelay = `${{(idx + jdx) * 0.05}}s`;
                        svg.appendChild(line);
                    }});
                }});
            }}
        }}
        
        setTimeout(createConnections, 100);
        </script>
        </body>
        </html>
        """
        
        return html
    
    def create_animated_prediction_html(self, architecture, days_ahead=1):
        """
        Create animated HTML/CSS neural network for predictions
        Similar to training animation but themed for inference/prediction
        """
        layers = list(architecture.items())
        num_layers = len(layers)
        
        html = """
        <!DOCTYPE html>
        <html>
        <head>
        <style>
            body {
                margin: 0;
                padding: 20px;
                background: #0a0a0a;
                font-family: Arial, sans-serif;
                overflow: hidden;
            }
            
            #network-container {
                width: 100%;
                height: 500px;
                position: relative;
                display: flex;
                align-items: center;
                justify-content: space-around;
            }
            
            .layer {
                display: flex;
                flex-direction: column;
                align-items: center;
                gap: 15px;
                z-index: 10;
            }
            
            .neuron {
                width: 20px;
                height: 20px;
                border-radius: 50%;
                border: 2px solid #ffffff;
                position: relative;
                animation: predictPulse 1.5s ease-in-out infinite;
            }
            
            @keyframes predictPulse {
                0%, 100% {
                    transform: scale(1);
                    opacity: 0.9;
                    box-shadow: 0 0 15px currentColor;
                }
                50% {
                    transform: scale(1.3);
                    opacity: 1;
                    box-shadow: 0 0 30px currentColor, 0 0 50px currentColor;
                }
            }
            
            .layer-label {
                color: #00ccff;
                font-size: 12px;
                font-weight: bold;
                margin-top: 10px;
                text-align: center;
                background: rgba(0, 0, 0, 0.8);
                padding: 5px 10px;
                border: 2px solid #00ccff;
                border-radius: 5px;
            }
            
            svg {
                position: absolute;
                top: 0;
                left: 0;
                width: 100%;
                height: 100%;
                z-index: 1;
            }
            
            .connection {
                stroke-width: 1.5;
                opacity: 0.4;
                animation: dataFlow 2s ease-in-out infinite;
            }
            
            @keyframes dataFlow {
                0% {
                    opacity: 0.2;
                    stroke-width: 1;
                }
                50% {
                    opacity: 1;
                    stroke-width: 3;
                }
                100% {
                    opacity: 0.2;
                    stroke-width: 1;
                }
            }
            
            .title {
                color: #00ccff;
                font-size: 24px;
                font-weight: bold;
                text-align: center;
                margin-bottom: 20px;
                text-shadow: 0 0 15px #00ccff;
            }
            
            .status {
                color: #00ff88;
                font-size: 16px;
                text-align: center;
                margin-top: 20px;
                padding: 10px;
                background: rgba(0, 0, 0, 0.8);
                border: 2px solid #00ff88;
                border-radius: 5px;
                animation: statusGlow 1.5s ease-in-out infinite;
            }
            
            @keyframes statusGlow {
                0%, 100% {
                    box-shadow: 0 0 15px #00ff88;
                }
                50% {
                    box-shadow: 0 0 35px #00ff88, 0 0 50px #00ff88;
                }
            }
            
            .predict-badge {
                display: inline-block;
                background: linear-gradient(135deg, #00ccff, #00ff88);
                color: #000;
                font-weight: bold;
                padding: 5px 15px;
                border-radius: 20px;
                font-size: 14px;
                animation: badgePulse 2s ease-in-out infinite;
            }
            
            @keyframes badgePulse {
                0%, 100% {
                    transform: scale(1);
                }
                50% {
                    transform: scale(1.1);
                }
            }
        </style>
        </head>
        <body>
        """
        
        if days_ahead > 1:
            html += f'<div class="title">🔮 Predicting Next {days_ahead} Days</div>'
        else:
            html += '<div class="title">🔮 Neural Network Prediction Active</div>'
        
        html += """
        <div id="network-container">
            <svg id="connections"></svg>
        """
        
        colors = self.colors
        layer_data = []
        
        for layer_idx, (layer_name, num_nodes) in enumerate(layers):
            max_display_nodes = min(num_nodes, 10)
            layer_data.append({
                'name': layer_name,
                'num_nodes': num_nodes,
                'display_nodes': max_display_nodes,
                'x_percent': (layer_idx / (num_layers - 1)) * 100 if num_layers > 1 else 50
            })
            
            color = colors[layer_idx % len(colors)]
            delay = layer_idx * 0.15
            
            html += f"""
            <div class="layer" style="flex: 1;">
            """
            
            for node_idx in range(max_display_nodes):
                node_delay = delay + (node_idx * 0.08)
                html += f"""
                <div class="neuron" style="background: {color}; color: {color}; animation-delay: {node_delay}s;"></div>
                """
            
            html += f"""
                <div class="layer-label">{layer_name.upper()}<br>{num_nodes} units</div>
            </div>
            """
        
        html += """
        </div>
        """
        
        if days_ahead > 1:
            html += f'<div class="status">⚡ Inference Active • <span class="predict-badge">Forecasting {days_ahead} Days</span> • Data flowing through network</div>'
        else:
            html += '<div class="status">⚡ Inference Active • <span class="predict-badge">Next-Day Prediction</span> • Monte Carlo sampling in progress</div>'
        
        html += """
        <script>
        """
        
        html += f"""
        const layerData = {str(layer_data).replace("'", '"')};
        const svg = document.getElementById('connections');
        const container = document.getElementById('network-container');
        const colors = {str(self.colors)};
        
        function createConnections() {{
            const layers = document.querySelectorAll('.layer');
            const containerRect = container.getBoundingClientRect();
            
            for (let i = 0; i < layers.length - 1; i++) {{
                const currentLayer = layers[i];
                const nextLayer = layers[i + 1];
                
                const currentNeurons = currentLayer.querySelectorAll('.neuron');
                const nextNeurons = nextLayer.querySelectorAll('.neuron');
                
                currentNeurons.forEach((currentNeuron, idx) => {{
                    nextNeurons.forEach((nextNeuron, jdx) => {{
                        const start = currentNeuron.getBoundingClientRect();
                        const end = nextNeuron.getBoundingClientRect();
                        
                        const x1 = start.left + start.width / 2 - containerRect.left;
                        const y1 = start.top + start.height / 2 - containerRect.top;
                        const x2 = end.left + end.width / 2 - containerRect.left;
                        const y2 = end.top + end.height / 2 - containerRect.top;
                        
                        const line = document.createElementNS('http://www.w3.org/2000/svg', 'line');
                        line.setAttribute('x1', x1);
                        line.setAttribute('y1', y1);
                        line.setAttribute('x2', x2);
                        line.setAttribute('y2', y2);
                        line.setAttribute('class', 'connection');
                        line.setAttribute('stroke', colors[(i + idx + jdx) % colors.length]);
                        line.style.animationDelay = `${{(idx + jdx) * 0.04}}s`;
                        svg.appendChild(line);
                    }});
                }});
            }}
        }}
        
        setTimeout(createConnections, 100);
        </script>
        </body>
        </html>
        """
        
        return html
