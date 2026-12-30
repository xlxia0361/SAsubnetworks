function [J, SOR, dissimilarity] = compute_network_separability(A, B)
% COMPUTE_NETWORK_SEPARABILITY
% Compute Jaccard similarity, spatial overlap ratio (Dice), and
% dissimilarity between two binary connectivity matrices.
%
% Inputs:
%   A, B : n x n binary matrices (0 = no connection, 1 = connection)
%
% Outputs:
%   J            : Jaccard similarity (intersection / union)
%   SOR          : spatial overlap ratio (Dice coefficient)
%   dissimilarity: 1 - J

    if ~isequal(size(A), size(B))
        error('A and B must have the same dimensions.');
    end

    if ~all(ismember(A(:), [0, 1])) || ~all(ismember(B(:), [0, 1]))
        warning('Input matrices are not strictly binary; consider binarizing first.');
    end

    n = size(A, 1);
    mask = true(n);
    mask(1:n+1:end) = false;   % exclude diagonal

    a = A(mask);
    b = B(mask);

    intersection = sum((a == 1) & (b == 1));
    unionSet     = sum((a == 1) | (b == 1));

    if unionSet == 0
        J = NaN;
    else
        J = intersection / unionSet;
    end

    totalOnes = sum(a == 1) + sum(b == 1);
    if totalOnes == 0
        SOR = NaN;
    else
        SOR = 2 * intersection / totalOnes;
    end

    if isnan(J)
        dissimilarity = NaN;
    else
        dissimilarity = 1 - J;
    end
end