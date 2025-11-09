"""
Visualization Module
Create interactive charts and plots using Plotly
"""

import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

def plot_booking_distribution(booking_proba, bins=50):
    """
    Plot booking probability distribution histogram
    
    Args:
        booking_proba: Array of booking probabilities
        bins: Number of bins for histogram
        
    Returns:
        Plotly figure object
    """
    fig = px.histogram(
        x=booking_proba,
        nbins=bins,
        title="📊 Booking Probability Distribution",
        labels={'x': 'Booking Probability', 'y': 'Count'},
        color_discrete_sequence=['#667eea']
    )
    
    fig.update_layout(
        showlegend=False,
        xaxis_title="Booking Probability",
        yaxis_title="Number of Customers",
        template="plotly_white",
        title_font_size=18,
        title_x=0.5
    )
    
    # Add threshold line if available
    fig.add_vline(
        x=0.3709, 
        line_dash="dash", 
        line_color="red",
        annotation_text="Threshold (0.37)",
        annotation_position="top"
    )
    
    return fig

def plot_channel_distribution(results_df):
    """
    Plot channel recommendation distribution (pie chart)
    
    Args:
        results_df: DataFrame with 'recommended_channel' column
        
    Returns:
        Plotly figure object
    """
    channel_counts = results_df['recommended_channel'].value_counts()
    
    fig = px.pie(
        values=channel_counts.values,
        names=channel_counts.index,
        title="📞 Channel Recommendation Distribution",
        color_discrete_sequence=['#667eea', '#764ba2'],
        hole=0.3  # Donut chart
    )
    
    fig.update_traces(
        textposition='inside',
        textinfo='percent+label',
        textfont_size=14
    )
    
    fig.update_layout(
        showlegend=True,
        template="plotly_white",
        title_font_size=18,
        title_x=0.5
    )
    
    return fig

def plot_priority_distribution(results_df):
    """
    Plot priority level distribution (bar chart)
    
    Args:
        results_df: DataFrame with 'priority_level' column
        
    Returns:
        Plotly figure object
    """
    priority_counts = results_df['priority_level'].value_counts().sort_index()
    
    # Define colors
    color_map = {
        'LOW': '#28a745',
        'MEDIUM': '#ffc107',
        'HIGH': '#dc3545'
    }
    
    colors = [color_map.get(str(level), '#667eea') for level in priority_counts.index]
    
    fig = go.Figure(data=[
        go.Bar(
            x=priority_counts.index.astype(str),
            y=priority_counts.values,
            marker_color=colors,
            text=priority_counts.values,
            textposition='outside'
        )
    ])
    
    fig.update_layout(
        title="⭐ Priority Level Distribution",
        xaxis_title="Priority Level",
        yaxis_title="Number of Customers",
        template="plotly_white",
        title_font_size=18,
        title_x=0.5,
        showlegend=False
    )
    
    return fig

def plot_channel_by_priority(results_df):
    """
    Plot channel distribution grouped by priority level
    
    Args:
        results_df: DataFrame with 'priority_level' and 'recommended_channel'
        
    Returns:
        Plotly figure object
    """
    # Create crosstab
    crosstab = pd.crosstab(
        results_df['priority_level'],
        results_df['recommended_channel']
    )
    
    fig = go.Figure()
    
    colors = {'PHONE': '#667eea', 'VISIT': '#764ba2'}
    
    for channel in crosstab.columns:
        fig.add_trace(go.Bar(
            name=channel,
            x=crosstab.index.astype(str),
            y=crosstab[channel],
            marker_color=colors.get(channel, '#667eea'),
            text=crosstab[channel],
            textposition='inside'
        ))
    
    fig.update_layout(
        title="📊 Channel Distribution by Priority Level",
        xaxis_title="Priority Level",
        yaxis_title="Count",
        barmode='stack',
        template="plotly_white",
        title_font_size=18,
        title_x=0.5,
        legend_title="Channel"
    )
    
    return fig

def plot_scatter_probabilities(results_df, sample_size=1000):
    """
    Scatter plot of booking vs channel probabilities
    
    Args:
        results_df: DataFrame with probability columns
        sample_size: Number of points to plot (for performance)
        
    Returns:
        Plotly figure object
    """
    # Sample if dataset is large
    if len(results_df) > sample_size:
        df_plot = results_df.sample(n=sample_size, random_state=42)
    else:
        df_plot = results_df
    
    fig = px.scatter(
        df_plot,
        x='booking_proba',
        y='channel_proba',
        color='priority_level',
        color_discrete_map={
            'LOW': '#28a745',
            'MEDIUM': '#ffc107',
            'HIGH': '#dc3545'
        },
        title="🎯 Booking vs Channel Probability",
        labels={
            'booking_proba': 'Booking Probability',
            'channel_proba': 'Channel Probability (VISIT)',
            'priority_level': 'Priority'
        },
        opacity=0.6
    )
    
    fig.update_layout(
        template="plotly_white",
        title_font_size=18,
        title_x=0.5
    )
    
    return fig

def create_summary_stats_cards(results_df, summary_dict=None):
    """
    Create summary statistics for display
    
    Args:
        results_df: Results dataframe
        summary_dict: Optional summary dictionary from get_capacity_recommendations
        
    Returns:
        Dictionary of summary statistics
    """
    stats = {
        'total_customers': len(results_df),
        'predicted_bookings': (results_df['predicted_booking'] == 'BOOKING').sum(),
        'booking_rate': (results_df['predicted_booking'] == 'BOOKING').mean() * 100,
        'visit_recommendations': (results_df['recommended_channel'] == 'VISIT').sum(),
        'phone_recommendations': (results_df['recommended_channel'] == 'PHONE').sum(),
        'high_priority': (results_df['priority_level'] == 'HIGH').sum(),
        'medium_priority': (results_df['priority_level'] == 'MEDIUM').sum(),
        'low_priority': (results_df['priority_level'] == 'LOW').sum(),
        'avg_booking_proba': results_df['booking_proba'].mean(),
        'avg_priority_score': results_df['priority_score'].mean()
    }
    
    # Add capacity summary if available
    if summary_dict:
        stats.update(summary_dict)
    
    return stats
