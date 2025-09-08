import { Component, OnInit, ChangeDetectorRef } from '@angular/core';
import { RouterOutlet } from '@angular/router';
import { FormsModule } from '@angular/forms';
import { CommonModule, TitleCasePipe } from '@angular/common';
import { HttpClient } from '@angular/common/http';

interface PredictionResult {
  movie: string;
  review: string;
  predicted_rating: number;
  sentiment: {
    label: string;
    compound_score: number;
    positive: number;
    negative: number;
    neutral: number;
  };
  confidence: number;
  model_used: string;
}

interface ModelStats {
  total_reviews: number;
  unique_movies: number;
  rating_correlation: number;
  average_rating: number;
  average_predicted_rating: number;
  rating_distribution: { [key: string]: number };
  sentiment_distribution: { [key: string]: number };
}

@Component({
  selector: 'app-root',
  imports: [RouterOutlet, FormsModule, CommonModule, TitleCasePipe],
  templateUrl: './app.component.html',
  styleUrl: './app.component.scss'
})
export class AppComponent implements OnInit {
  title = 'Movie Rating Predictor';
  
  // Form data
  movieTitle: string = '';
  reviewText: string = '';
  
  // Results
  predictionResult: PredictionResult | null = null;
  modelStats: ModelStats | null = null;
  errorMessage: string = '';
  isLoading: boolean = false;
  
  // API base URL
  private apiUrl = 'http://localhost:5000';
  
  constructor(private http: HttpClient, private cdr: ChangeDetectorRef) {}
  
  ngOnInit() {
    this.loadModelStats();
  }
  
  predictRating() {
    console.log('=== Starting Prediction ===');
    console.log('Movie:', this.movieTitle);
    console.log('Review:', this.reviewText);
    
    if (!this.movieTitle.trim() || !this.reviewText.trim()) {
      this.errorMessage = 'Please enter both movie title and review text.';
      return;
    }
    
    this.isLoading = true;
    this.errorMessage = '';
    this.predictionResult = null;
    
    const requestBody = {
      movie: this.movieTitle.trim(),
      review: this.reviewText.trim()
    };
    
    console.log('Sending request to:', `${this.apiUrl}/predict`);
    console.log('Request body:', requestBody);
    
    this.http.post<PredictionResult>(`${this.apiUrl}/predict`, requestBody)
      .subscribe({
        next: (result) => {
          console.log('=== SUCCESS! ===');
          console.log('Full result:', result);
          console.log('Result type:', typeof result);
          console.log('Result keys:', Object.keys(result));
          
          this.predictionResult = result;
          this.isLoading = false;
          
          console.log('predictionResult set to:', this.predictionResult);
          console.log('isLoading set to:', this.isLoading);
          this.cdr.markForCheck();
          this.cdr.detectChanges();
        },
        error: (error) => {
          console.error('=== ERROR ===');
          console.error('Full error:', error);
          console.error('Error message:', error.message);
          console.error('Error status:', error.status);
          
          this.errorMessage = error.error?.error || 'Failed to predict rating. Please try again.';
          this.isLoading = false;
          this.cdr.markForCheck();
          this.cdr.detectChanges();
        }
      });
  }
  
  loadModelStats() {
    this.http.get<ModelStats>(`${this.apiUrl}/stats`)
      .subscribe({
        next: (stats) => {
          this.modelStats = stats;
          this.cdr.markForCheck();
          this.cdr.detectChanges();
        },
        error: (error) => {
          console.error('Error loading stats:', error);
          this.cdr.markForCheck();
          this.cdr.detectChanges();
        }
      });
  }
  
  getRatingDescription(rating: number): string {
    if (rating >= 9) return 'Outstanding!';
    if (rating >= 8) return 'Excellent!';
    if (rating >= 7) return 'Very Good';
    if (rating >= 6) return 'Good';
    if (rating >= 5) return 'Average';
    if (rating >= 4) return 'Below Average';
    if (rating >= 3) return 'Poor';
    if (rating >= 2) return 'Very Poor';
    return 'Terrible';
  }
  
  clearError() {
    this.errorMessage = '';
  }
  
  clearForm() {
    this.movieTitle = '';
    this.reviewText = '';
    this.predictionResult = null;
    this.errorMessage = '';
  }
}
