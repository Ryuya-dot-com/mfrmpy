# Fit the same observed essay ratings with one or two fixed loading dimensions.
args <- commandArgs(trailingOnly = TRUE)
stopifnot(length(args) %in% 1:2)
out <- args[1]
read_design <- function(model) {
    d <- jsonlite::fromJSON(file.path(out, paste0("tam_", model, ".json")))
    colnames(d$resp) <- paste(d$profiles$Item, d$profiles$Rater, d$occurrence, sep = "_")
    rownames(d$resp) <- d$pid
    dimnames(d$A) <- list(colnames(d$resp), d$scores, d$parameters)
    dimnames(d$B) <- list(colnames(d$resp), d$scores, d$dimensions)
    d
}
estimate <- function(d, model) {
    dims <- length(d$dimensions)
    fixed <- cbind(seq_len(dims), seq_len(dims), 1)
    if (dims == 2) fixed <- rbind(fixed, c(1, 2, .35))
    fit <- TAM::tam.mml(resp = d$resp, A = d$A, B = d$B, ndim = dims,
                        variance.fixed = fixed, beta.fixed = cbind(1, seq_len(dims), 0),
                        control = list(nodes = seq(-6, 6, .5), conv = 1e-8, convD = 1e-8,
                                       convM = 1e-8, maxiter = 800), verbose = FALSE)
    stopifnot(fit$iter < 800, all(is.finite(fit$xsi$xsi)), isTRUE(all.equal(fit$B, d$B, check.attributes = FALSE)),
              isTRUE(all.equal(fit$A, d$A, check.attributes = FALSE)))
    coefficient <- match("R2_language", d$parameters)
    data.frame(model = model, ratings = sum(!is.na(d$resp)), truth = .8,
               R2_language = fit$xsi$xsi[coefficient], iterations = fit$iter)
}
models <- c("1D", "2D")
designs <- lapply(models, read_design)
stopifnot(identical(designs[[1]]$resp, designs[[2]]$resp))
results <- do.call(rbind, Map(estimate, designs, models))
print(results, row.names = FALSE, digits = 5)
write.csv(results, file.path(out, "tam_estimates.csv"), row.names = FALSE)

# Optional repetition with fresh essays and ratings, keeping exactly the same allocation.
if (length(args) == 2) {
    repetitions <- as.integer(args[2])
    stopifnot(is.finite(repetitions), repetitions >= 2)
    set.seed(20261204)
    d <- designs[[2]]
    simulate_scores <- function() {
        n <- nrow(d$resp)
        theta <- matrix(rnorm(n * 2), n, 2) %*% chol(matrix(c(1, .35, .35, 1), 2, 2))
        scores <- d$resp
        for (item in seq_len(ncol(scores))) {
            include <- !is.na(scores[, item])
            eta <- theta[include, , drop = FALSE] %*% t(d$B[item, , ])
            eta <- sweep(eta, 2, drop(d$A[item, , ] %*% d$generating_coefficients), "+")
            probs <- exp(eta)
            probs <- probs / rowSums(probs)
            u <- runif(nrow(probs))
            scores[include, item] <- as.integer(u > probs[, 1]) + as.integer(u > probs[, 1] + probs[, 2])
        }
        scores
    }
    draws <- vector("list", repetitions)
    for (i in seq_len(repetitions)) {
        y <- simulate_scores()
        draws[[i]] <- do.call(rbind, Map(function(spec, model) {
            spec$resp <- y
            tryCatch(data.frame(replicate=i, model=model, estimate=estimate(spec, model)$R2_language,
                                error=NA_character_), error=function(e) {
                data.frame(replicate=i, model=model, estimate=NA_real_, error=conditionMessage(e))
            })
        }, designs, models))
    }
    draws <- do.call(rbind, draws)
    write.csv(draws, file.path(out, "tam_repetitions.csv"), row.names=FALSE)
    for (model in models) {
        x <- na.omit(draws$estimate[draws$model == model])
        cat(sprintf("%s returned %d/%d, mean %.4f, SD %.4f, MCSE(mean) %.4f\n",
                    model, length(x), repetitions, mean(x), sd(x), sd(x)/sqrt(length(x))))
    }
    delta <- na.omit(draws$estimate[draws$model == "2D"] - draws$estimate[draws$model == "1D"])
    cat(sprintf("Paired 2D - 1D: %d/%d, mean %.4f, MCSE %.4f\n", length(delta), repetitions,
                mean(delta), sd(delta)/sqrt(length(delta))))
}
