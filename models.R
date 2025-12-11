library(tm)
library(Matrix)
library(glmnet)
library(caret)
library(e1071)
library(R.utils)
library(randomForest)
library(xgboost)


# Read csv file from NOTE: bassam should add his own path in windows 

news <- read.csv("/home/mada/theIdiot/progZone/StatTask/news.csv")

#
#
#                OVERVIEW TO THE DATE
#  1. how many rows and cols are there ?
#  2. the type of cols
#  3. is there any duplicates?
#  4. how about nulls ?
#  
# 
summary(news)
duplicated_rows <- sum(duplicated(news[c("title","text")]))
printf("Duplicated rows in Tilte & Text %d \n", duplicated_rows)
# helper function to count the missing values or empty field

empty_or_null <- function (x){
  is.na(x) | trimws(x) == ""
}

# apply this function on news recursivly
missing_title <- sum(empty_or_null(news$title))
printf("Missing Values in Tilte %d \n", missing_title)
missing_text <- sum(empty_or_null(news$text))
printf("Missing Values in Text  %d \n", missing_text)

wrong_values_in_label <- sum(!news$label %in% c("FAKE","REAL")) 
printf("Missing Values in label  %d \n", wrong_values_in_label)


# what we saw here is
#    1. we have 7797 row (too large dataset)
#    2. we have 141 cols ( 4 orginals, rest is created by R)
#    3. the types of cols are all chars
#    4. there are a lot of duplicates #625
#    5. there are  a lot of nulls  #902 #612
#    6. in label field we found that despite having only two values in this
#       fields ( FAKE, REAL) we found other values which should be handled #1480

#
#
#
#           DATA PREPROCESSING : FISRT STEP
#       1. restrict the number of cols to be just 3 cols (title,text,label)
#       2. remove the duplicates and nulls as well
#       3. restrict the values in label field to be (FAKE, REAL)
#           
news <- news[, c("title", "text", "label")]
news <- news[!duplicated(news),]
news <- news[!is.na(news$title) & !is.na(news$text) & !is.na(news$label),]
news <- news[
trimws(news$title) != "" &
trimws(news$text) != "" &
trimws(news$label) != "",
]

news$label <- trimws(news$label)
news$label <- toupper(news$label)
news <- news[news$label %in% c("FAKE", "REAL"),]

duplicated_rows <- sum(duplicated(news[c("title","text")]))
printf("AFTER PREPROCESSING: Duplicated rows in Tilte & Text %d \n", duplicated_rows)
# helper function to count the missing values or empty field

# apply this function on news recursivly
missing_title <- sum(empty_or_null(news$title))
printf("AFTER PREPROCESSING: Missing Values in Tilte %d \n", missing_title)
missing_text <- sum(empty_or_null(news$text))
printf("AFTER PREPROCESSING: Missing Values in Text  %d \n", missing_text)

wrong_values_in_label <- sum(!news$label %in% c("FAKE","REAL")) 
printf("AFTER PREPROCESSING: Missing Values in label  %d \n", wrong_values_in_label)

#
#
#
#           DATA PREPROCESSING : SECOND STEP (setting up the text, title data)
#         1. Feature Enginnering on (text,title) -> wholeText 
#         2. Setting up the wholeText because we are working
#            with texts so we need to make stuff like @1 normalizing
#            the data so all the chars become lowercase, @2 remove all
#            the unmeanningful text like the, a , an because it will 
#            not help you detecting Fake texts at all @3 remove special            charcters like \n \ ? ! @4 remove any spaces in the text  
# 

wholeText <- paste(news$title, news$text)

wholeText <- tolower(wholeText)
wholeText <- gsub("[^a-z]", " ", wholeText)
wholeText <- trimws(wholeText)

#
#
#         DATA PREPROCESSING: THIRD STEP (Manipluating Data)
#       1. we will take the wholeText and put it in corups which is a thing to contains all the articles we have and we will be able to do some operation to it like weighting the text, and
#  count the sparse texts to avoid high dirty data
#       2. Transformers: we will use the transformers to manipulate the data to be in the best representation ever
#       3. so we will use trans to remove the unnessary words , count words, weight them , etc
#      
# 
#       
# 

corpus <- Corpus(VectorSource(wholeText))
corpus <- tm_map(corpus, removeWords, stopwords("english"))
corpus <- tm_map(corpus, stripWhitespace)

#        DATA PREPROCESSING: FORTH STEP (Make The data at the perfect shape) / DTM
#      1. DTM: becuase we need to after all convert the texts to numerical representation so the model will be able to grasp it, we need to conver t our corpus to numerical.
#     2. The technique we will use is Weighting, which removes the words that are extremely frequent all over the articles which will not help us so we only care about the unique values withing each article to really detect Fake ones
#    3. we remove the sparse words with 99% perc so far
#       

dtm <- DocumentTermMatrix(corpus,control = list(
                                                weighting = weightTfIdf
                                                ))

dtm <- removeSparseTerms(dtm, 0.99)
dtm_matrix <- as.matrix(dtm)
dtm_matrix <- Matrix(dtm_matrix,sparse = TRUE)


#
#
#
#        SPLITTING THE DATA ( 80% trainnig , 20 % testing)
#
# 


set.seed(123)

train_start <- sample(1:nrow(news), 0.8*nrow(news))

# trainning (train set , test set)

dtm_train <- dtm_matrix[train_start, ]
dtm_test <- dtm_matrix[-train_start, ]

# testing ( train set, test set)
# convert the label to 0 , 1 ( label encoding first)
converted_label <- ifelse(news$label == "FAKE", 0 , 1)

train_y <- converted_label[train_start]
test_y <- converted_label[-train_start]

#
#
#
#           MODELS AKA Babes
#       1. Logistic regression
#       2. SVM
#       3. Random Forest
#       4. Xgboost
#       

#
#
#        LOGISTIC REG.
# 
log_model <- cv.glmnet(x=dtm_train, y = train_y,family="binomial", alpha = 0)

log_prediction <- predict(log_model,dtm_test,type ="class")

log_prediction_overall <- ifelse(log_prediction == 1, "REAL", "FAKE")

confusionMatrix(factor(log_prediction_overall),factor(ifelse(test_y == 1, "REAL", "FAKE")))


#
#
#        SVM
# 
svm_x_train <- as.matrix(dtm_train,"sparseMatrix")
svm_x_test <- as.matrix(dtm_test,"sparseMatrix")

svm_y_train <- factor(news$label[train_start],levels = c("FAKE","REAL"))
svm_y_test <- factor(news$label[-train_start],levels = c("FAKE","REAL"))

svm_model <- svm(
  x = svm_x_train,
  y = svm_y_train,
  kernel = "linear",
  cost = 1,
  scale = FALSE
)

svm_prediction <- predict(svm_model, svm_x_test)

confusionMatrix(svm_prediction, svm_y_test)



#
#
#           RANDOM FORST
# 

randomF_train <- as.matrix(dtm_train)
randomF_test <- as.matrix(dtm_test)

randomF_train_label <- factor(ifelse(train_y == 1, "REAL", "FAKE"),levels = c("FAKE","REAL"))
randomF_test_label <- factor(ifelse(test_y == 1, "REAL", "FAKE"),levels = c("FAKE","REAL"))

rf_model <- randomForest(
  x = randomF_train,
  y = randomF_train_label,
  ntree = 300,
  mtry = sqrt(ncol(randomF_train))
)

rf_predection <- predict(rf_model, randomF_test)

confusionMatrix(rf_predection, randomF_test_label)


#
#
#      XGBOOST
# 

xgTrain <- xgb.DMatrix(data = dtm_train, label = train_y)
xgTest <- xgb.DMatrix(data = dtm_test, label = test_y)

params <- list(
  objective = "binary:logistic",
  eval_metric = "logloss",
  max_depth = 0,
  eta = 0.2,
  subsample = 0.8,
  colsample_bytree = 0.8
)

xgb_model <- xgb.train(
  params = params,
  data = xgTrain,
  nrounds = 120,
  verbose = 0
)

xgb_pred_prob <- predict(xgb_model,xgTest)
xgb_pred <- ifelse(xgb_pred_prob > 0.5, "REAL", "FAKE")

confusionMatrix(
  factor(xgb_pred),
  factor(ifelse(test_y == 1, "REAL", "FAKE"))
)
