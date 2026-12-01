% Append a new batch of comparison rows.
% This accumulates metrics across processed CPIs without changing their schema.
function T=appendComparisonTable(T,U)
    if isempty(U),return;end                                         % Return the new rows directly if the accumulated table is empty.
    if isempty(T),T=U;else,T=[T;U];end                               % Return the new rows directly if the accumulated table is empty.
end
