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
