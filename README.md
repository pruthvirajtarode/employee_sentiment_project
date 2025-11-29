# Employee Sentiment Analysis

**Project deliverables:** Jupyter Notebook, helper scripts, README, .env.example, and sample dataset (provided).

## Overview
This project performs sentiment analysis on employee feedback, conducts EDA, computes monthly sentiment scores, ranks employees, identifies flight risk, and fits a linear regression to sentiment trends.

## Files
- `Employee_Sentiment_Analysis.ipynb` - Main notebook with code and visualizations.
- `notebook_equivalent.py` - Python script equivalent (can be run to reproduce analysis).
- `.env.example` - Example environment variables (if needed for secrets).

## How to run
1. Create a virtual environment:

```
python -m venv venv
source venv/bin/activate  # Linux/Mac
venv\Scripts\activate     # Windows
```

2. Install required packages:

```
pip install -r requirements.txt
```

3. Open and run the notebook:

```
jupyter notebook Employee_Sentiment_Analysis.ipynb
```

## Notes
- The notebook uses `TextBlob` for sentiment labeling by default, falling back to `VADER` if TextBlob is not available.
- If you use large datasets, increase memory or process in chunks.

## Dataset
Provided dataset preview (first 5 rows):

```
Subject,body,date,from
EnronOptions Update!,"EnronOptions Announcement


We have updated the EnronOptions =01) Your Stock Option Program web site!  =
The=20
web site now contains specific details of the EnronOptions Program includin=
g=20
the December 29, 2000 grant price and additional information on employee=20
eligibility.

Access EnronOptions =01) Your Stock Option Program web site by clicking on=
=20
http://hrweb.enron.com or by typing the address into your web browser.

We hope you find the revised site helpful in addressing your questions abou=
t=20
the EnronOptions Program.  If you have any additional questions, please=20
contact your H.R. Representative.

Stay tuned for more information throughout March and April 2001.",5/10/2010,sally.beck@enron.com
(No Subject),"Marc,

Unfortunately, today is not going to work for the revenue model for mid & 
back office services meeting.  How about this coming Monday, Feb 26 from 1:00 
- 2:30 pm?  I have penciled in that time for Sally, Mary Solmonson & James 
Scribner.  Please let me know if that will work for you.

Thanks,
Patti x39106",7/29/2010,eric.bass@enron.com
Phone Screen  Interview - Shannon L. Burnham,"When: Wednesday, June 06, 2001 10:00 AM-11:00 AM (GMT-06:00) Central Time (US & Canada).
Where:  @ 10:00am CST  (225) 931-8111

*~*~*~*~*~*~*~*~*~*

 ",7/25/2011,sally.beck@enron.com
RE: My new work email,"we were thinking papasitos (we can meet somewhere closer to you this time) 
again at around 8




Jason Bass <JBass@stdauto.com> on 02/21/2001 11:22:45 AM
",3/25/2010,johnny.palmer@enron.com
Bet,"Since you never gave me the $20 for the last time we bet on CU/Texas, I figured I would give you the chance to go double or nothing on the second round.  I think the line is Texas -9.  Let me know.",5/21/2011,lydia.delgado@enron.com

```

## Columns detected in the dataset
['Subject', 'body', 'date', 'from']

## Contact
Prepared by: Pruthviraj
