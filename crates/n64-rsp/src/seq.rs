//! Macros that expand a const-generic item over the values 0..64.

/// `seq64!(value, N => expr)`: `match value { 0 => { const N: u32 = 0; expr } ... }`
/// for 0..64 (`value` must be < 64).
#[macro_export]
#[doc(hidden)]
macro_rules! seq64 {
    ($v:expr, $N:ident => $body:expr) => {
        $crate::seq64!(@arms $v, $N, $body,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    (@arms $v:expr, $N:ident, $body:expr, $($n:literal)*) => {
        match $v {
            $($n => {
                const $N: u32 = $n;
                $body
            })*
            _ => unreachable!(),
        }
    };
}

/// `arr64!(f)`: `[f::<0>, f::<1>, ..., f::<63>]`; `arr64!(f, c)`:
/// `[f::<0, c>, ..., f::<63, c>]` (each coerced to `Handler`); `arr64!(f as T)`
/// and `arr64!(f, c as T)` coerce to `T` instead.
#[macro_export]
#[doc(hidden)]
macro_rules! arr64 {
    ($f:ident as $T:ty) => {
        $crate::arr64!(@listt $f, $T,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    ($f:ident, $c:literal as $T:ty) => {
        $crate::arr64!(@list2t $f, $c, $T,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    (@listt $f:ident, $T:ty, $($n:literal)*) => {
        [$($f::<$n> as $T),*]
    };
    (@list2t $f:ident, $c:literal, $T:ty, $($n:literal)*) => {
        [$($f::<$n, $c> as $T),*]
    };
    ($f:ident) => {
        $crate::arr64!(@list $f,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    ($f:ident, $c:literal) => {
        $crate::arr64!(@list2 $f, $c,
            0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31
            32 33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61 62 63)
    };
    (@list $f:ident, $($n:literal)*) => {
        [$($f::<$n> as Handler),*]
    };
    (@list2 $f:ident, $c:literal, $($n:literal)*) => {
        [$($f::<$n, $c> as Handler),*]
    };
}
