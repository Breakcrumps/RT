#include "history/main1.h"
#include "history/main2.h"
#include "history/main3.h"
#include "history/main4.h"
#include "history/main5.h"

int main(int argc, char **argv)
{
    main1(), main2(), main3(argc, argv), main4(argc, argv), main5(argc, argv);
    return 0;
}